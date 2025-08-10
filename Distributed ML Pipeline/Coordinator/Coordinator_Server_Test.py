import unittest
import grpc
from concurrent import futures
import time
from unittest.mock import Mock

import Protocols.Messages as messages
import Protocols.Services as services
import Device.Device_Server as gpu_device_server
import Coordinator.Coordinator_Server as gpu_coordinator_server

from gpu_coordinator_server import GPUCoordinatorServer
from gpu_device_server import GPUDeviceServer

def start_gpu_device_server(device_id, mem_size):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    device_server = GPUDeviceServer(device_id, mem_size)
    services.add_GPUDeviceServicer_to_server(device_server, server)
    port = server.add_insecure_port('localhost:0')
    server.start()
    addr = f'localhost:{port}'
    stop_func = lambda: server.stop(grace=None)
    return addr, stop_func

def start_coordinator_server():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    coord_server = GPUCoordinatorServer()
    services.add_GPUCoordinatorServicer_to_server(coord_server, server)
    port = server.add_insecure_port('localhost:0')
    server.start()
    addr = f'localhost:{port}'
    stop_func = lambda: (coord_server.Stop(), server.stop(grace=None))
    return coord_server, addr, stop_func

class TestCoordinator(unittest.TestCase):
    def test_comm_init_with_invalid_devices(self):
        addr, stop_fn = start_gpu_device_server(1, 0x1000)
        
        _, coord_addr, coord_stop = start_coordinator_server()

        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)

        req = messages.CommInitRequest(
            numDevices=3,
            deviceAddresses=[addr, "localhost:99999", "wrongformat"]
        )

        with self.assertRaises(grpc.RpcError) as e:
            coord_client.CommInit(req)
        
        self.assertEqual(e.exception.code(), grpc.StatusCode.INTERNAL)
        
        stop_fn()
        coord_stop()
        conn.close()

    def test_memcpy_host_to_device_and_device_to_host(self):
        addr, stop_fn = start_gpu_device_server(1, 0x1000)
        
        _, coord_addr, coord_stop = start_coordinator_server()

        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)

        req = messages.CommInitRequest(
            numDevices=1,
            deviceAddresses=[addr]
        )
        resp = coord_client.CommInit(req)
        self.assertTrue(resp.success)
        comm_id = resp.commId

        host_data = b"Hello GPU!"
        h2d_req = messages.MemcpyRequest(
            hostToDevice=messages.MemcpyHostToDeviceRequest(
                hostSrcData=host_data,
                dstDeviceId=messages.DeviceId(value=resp.devices[0].deviceId.value),
                dstMemAddr=messages.MemAddr(value=0x1000),
            )
        )
        h2d_resp = coord_client.Memcpy(h2d_req)
        self.assertTrue(h2d_resp.hostToDevice.success)

        d2h_req = messages.MemcpyRequest(
            deviceToHost=messages.MemcpyDeviceToHostRequest(
                srcDeviceId=messages.DeviceId(value=resp.devices[0].deviceId.value),
                srcMemAddr=messages.MemAddr(value=0x1000),
                numBytes=len(host_data),
            )
        )

        d2h_resp = coord_client.Memcpy(d2h_req)
        self.assertEqual(d2h_resp.deviceToHost.dstData, host_data)

        destroy_resp = coord_client.CommDestroy(messages.CommDestroyRequest(commId=comm_id))
        self.assertTrue(destroy_resp.success)

        stop_fn()
        coord_stop()
        conn.close()

    def test_group_operations_without_comm(self):
        _, coord_addr, coord_stop = start_coordinator_server()

        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)

        non_existent_comm_id = 9999

        with self.assertRaises(grpc.RpcError) as e:
            coord_client.GroupStart(messages.GroupStartRequest(commId=non_existent_comm_id))
        self.assertEqual(e.exception.code(), grpc.StatusCode.NOT_FOUND)

        with self.assertRaises(grpc.RpcError) as e:
            coord_client.GroupEnd(messages.GroupEndRequest(commId=non_existent_comm_id))
        self.assertEqual(e.exception.code(), grpc.StatusCode.NOT_FOUND)

        coord_stop()
        conn.close()

    def test_comm_destroy_invalid_id(self):
        _, coord_addr, coord_stop = start_coordinator_server()

        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)

        invalid_comm_id = 8888
        with self.assertRaises(grpc.RpcError) as e:
            coord_client.CommDestroy(messages.CommDestroyRequest(commId=invalid_comm_id))
        
        self.assertEqual(e.exception.code(), grpc.StatusCode.NOT_FOUND)

        coord_stop()
        conn.close()

    def test_coordinator_all_reduce_ring(self):
        device_count = 3
        stops = [None] * device_count
        
        device_addrs = [None] * device_count
        for i in range(device_count):
            addr, stop_fn = start_gpu_device_server(i + 1, 0x1000)
            device_addrs[i] = addr
            stops[i] = stop_fn
        
        _, coord_addr, coord_stop = start_coordinator_server()
        
        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)
        
        req = messages.CommInitRequest(
            numDevices=device_count,
            deviceAddresses=device_addrs
        )
        resp = coord_client.CommInit(req)
        self.assertTrue(resp.success)
        comm_id = resp.commId

        gstart_resp = coord_client.GroupStart(messages.GroupStartRequest(commId=comm_id))
        self.assertTrue(gstart_resp.success)
        
        ar_resp = coord_client.AllReduceRing(messages.AllReduceRingRequest(
            commId=comm_id,
            count=16,
        ))
        
        self.assertTrue(ar_resp.success)

        status_resp = coord_client.GetCommStatus(messages.GetCommStatusRequest(commId=comm_id))
        self.assertEqual(status_resp.status, messages.Status.SUCCESS)

        gend_resp = coord_client.GroupEnd(messages.GroupEndRequest(commId=comm_id))
        self.assertTrue(gend_resp.success)

        destroy_resp = coord_client.CommDestroy(messages.CommDestroyRequest(commId=comm_id))
        self.assertTrue(destroy_resp.success)
        
        for stop_fn in stops:
            if stop_fn:
                stop_fn()
        coord_stop()
        conn.close()

    def test_all_reduce_ring_single_device(self):
        addr, stop_fn = start_gpu_device_server(1, 0x1000)
        
        _, coord_addr, coord_stop = start_coordinator_server()
        
        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)
        
        req = messages.CommInitRequest(
            numDevices=1,
            deviceAddresses=[addr]
        )
        resp = coord_client.CommInit(req)
        self.assertTrue(resp.success)
        comm_id = resp.commId
        
        ar_resp = coord_client.AllReduceRing(messages.AllReduceRingRequest(commId=comm_id))
        self.assertTrue(ar_resp.success)
        
        status_resp = coord_client.GetCommStatus(messages.GetCommStatusRequest(commId=comm_id))
        self.assertEqual(status_resp.status, messages.Status.SUCCESS)

        destroy_resp = coord_client.CommDestroy(messages.CommDestroyRequest(commId=comm_id))
        self.assertTrue(destroy_resp.success)
        
        stop_fn()
        coord_stop()
        conn.close()

    def test_coordinator_device_failure(self):
        device_count = 2
        stops = [None] * device_count
        device_addrs = [None] * device_count
        for i in range(device_count):
            addr, stop_fn = start_gpu_device_server(i + 1, 0x1000)
            device_addrs[i] = addr
            stops[i] = stop_fn
        
        _, coord_addr, coord_stop = start_coordinator_server()
        
        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)
        
        req = messages.CommInitRequest(
            numDevices=device_count,
            deviceAddresses=device_addrs
        )
        resp = coord_client.CommInit(req)
        self.assertTrue(resp.success)
        comm_id = resp.commId
        
        stops[0]()
        stops[0] = None

        time.sleep(6)
        
        status_resp = coord_client.GetCommStatus(messages.GetCommStatusRequest(commId=comm_id))
        self.assertEqual(status_resp.status, messages.Status.FAILED)
        
        for stop_fn in stops:
            if stop_fn:
                stop_fn()
        coord_stop()
        conn.close()


if __name__ == '__main__':
    unittest.main()

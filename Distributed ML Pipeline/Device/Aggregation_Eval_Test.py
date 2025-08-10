import unittest
import grpc
from concurrent import futures
import time

import Protocols.Messages as messages
import Protocols.Services as services
import Device.Device_Server as gpu_device_server
import Coordinator.Coordinator_Server as gpu_coordinator_server

from gpu_device_server import GPUDeviceServer
from gpu_coordinator_server import GPUCoordinatorServer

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

class TestAllReduce(unittest.TestCase):
    def test_all_reduce_comparison(self):
        device_count = 3
        stops = [None] * device_count
        device_addrs = [None] * device_count
        for i in range(device_count):
            addr, stop_fn = start_gpu_device_server(i + 1, 0x2000)
            device_addrs[i] = addr
            stops[i] = stop_fn
        
        _, coord_addr, coord_stop = start_coordinator_server()

        conn = grpc.insecure_channel(coord_addr)
        coord_client = services.GPUCoordinatorStub(conn)
        
        ctx = Mock()

        init_req = messages.CommInitRequest(
            numDevices=device_count,
            deviceAddresses=device_addrs
        )
        init_resp = coord_client.CommInit(init_req)
        self.assertTrue(init_resp.success)
        self.assertEqual(len(init_resp.devices), device_count)
        comm_id = init_resp.commId

        data_size = 1024 * 1024
        initial_data = bytearray(data_size)
        for i in range(data_size):
            initial_data[i] = 1

        for dev in init_resp.devices:
            h2d_req = messages.MemcpyRequest(
                hostToDevice=messages.MemcpyHostToDeviceRequest(
                    hostSrcData=initial_data,
                    dstDeviceId=dev.deviceId,
                    dstMemAddr=messages.MemAddr(value=0x1000)
                )
            )
            coord_client.Memcpy(h2d_req)
        
        latency_ms = 10

        naive_start = time.time()
        naive_resp = coord_client.NaiveAllReduce(messages.NaiveAllReduceRequest(
            commId=comm_id,
            dataSize=data_size,
            latencyMs=latency_ms,
        ))
        naive_elapsed = int((time.time() - naive_start) * 1000)
        self.assertTrue(naive_resp.success)

        ring_start = time.time()
        ring_resp = coord_client.AllReduceRing(messages.AllReduceRingRequest(
            commId=comm_id,
            count=data_size // 4,
        ))
        ring_elapsed = int((time.time() - ring_start) * 1000)
        self.assertTrue(ring_resp.success)

        print("\n--- AllReduce Comparison ---")
        print(f"Naive AllReduce: Time={naive_elapsed}ms, DataTransferred={naive_resp.totalDataTransferred} bytes")
        print(f"Ring AllReduce:  Time={ring_elapsed}ms")

        destroy_resp = coord_client.CommDestroy(messages.CommDestroyRequest(commId=comm_id))
        self.assertTrue(destroy_resp.success)
        
        for stop_fn in stops:
            stop_fn()
        coord_stop()
        conn.close()

if __name__ == '__main__':
    unittest.main()

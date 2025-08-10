import grpc
from concurrent import futures
import time
import threading
import logging

import Protocols.Messages as messages
import Protocols.Services as services

class CommStatus:
    IN_PROGRESS = 0
    SUCCESS = 1
    FAILED = 2

class DeviceInfo:
    def __init__(self, rank, device_id, addr, client):
        self.rank = rank
        self.device_id = device_id
        self.addr = addr
        self.client = client
        self.last_health = time.time()

class Communicator:
    def __init__(self, comm_id):
        self.id = comm_id
        self.devices = []
        self.status = CommStatus.IN_PROGRESS
        self.mu = threading.Lock()
        self.group_active = False

class GPUCoordinatorServer(services.GPUCoordinatorServicer):
    def __init__(self):
        self.mu = threading.Lock()
        self.next_comm_id = 1
        self.communicators = {}
        self.health_interval = 5
        self.stop_health_ch = threading.Event()
        self.host_memory = {}
        self.health_thread = threading.Thread(target=self.health_check_loop)
        self.health_thread.daemon = True
        self.health_thread.start()

    def Stop(self):
        self.stop_health_ch.set()
        self.health_thread.join()

    def health_check_loop(self):
        while not self.stop_health_ch.is_set():
            time.sleep(self.health_interval)
            self.check_all_communicator_health()

    def check_all_communicator_health(self):
        with self.mu:
            for comm_id, comm in self.communicators.items():
                self.check_communicator_health(comm)

    def check_communicator_health(self, comm):
        with comm.mu:
            if comm.status == CommStatus.FAILED:
                return

            alive_devices = []
            failed_devices = []

            for d in comm.devices:
                try:
                    metadata_request = messages.GetDeviceMetadataRequest()
                    metadata_response = d.client.GetDeviceMetadata(metadata_request, timeout=2)
                    alive_devices.append(d)
                except grpc.RpcError as e:
                    logging.error(f"Device {d.device_id} at {d.addr} unreachable: {e}")
                    failed_devices.append(d)
            
            comm.devices = alive_devices
            if len(failed_devices) > 0:
                logging.error(f"Communicator {comm.id} lost devices; marking as FAILED")
                comm.status = CommStatus.FAILED

    def CommInit(self, request, context):
        with self.mu:
            comm_id = self.next_comm_id
            self.next_comm_id += 1

            devices = []
            errors = []

            for i, addr in enumerate(request.deviceAddresses):
                client = None
                err = None
                for attempt in range(3):
                    try:
                        conn = grpc.insecure_channel(addr)
                        client = services.GPUDeviceStub(conn)
                        break
                    except Exception as e:
                        err = e
                        logging.warning(f"Attempt {attempt + 1} to connect to device at {addr} failed: {e}")
                        time.sleep(0.5)
                
                if err:
                    errors.append(f"failed to connect to device at {addr}: {err}")
                    continue

                try:
                    md_resp = client.GetDeviceMetadata(messages.GetDeviceMetadataRequest())
                    devices.append(DeviceInfo(uint32(i), md_resp.metadata.deviceId.value, addr, client))
                except grpc.RpcError as e:
                    errors.append(f"GetDeviceMetadata failed for {addr}: {e}")
                    continue

            if errors:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"CommInit encountered errors: {', '.join(errors)}")
                return None

            comm = Communicator(comm_id)
            comm.devices = devices
            self.communicators[comm_id] = comm

            dev_metas = [
                messages.DeviceMetadata(
                    deviceId=messages.DeviceId(value=d.device_id),
                    minMemAddr=messages.MemAddr(value=0x1000),
                    maxMemAddr=messages.MemAddr(value=0x2000),
                )
                for d in devices
            ]

            return messages.CommInitResponse(success=True, commId=comm_id, devices=dev_metas)

    def Memcpy(self, request, context):
        with self.mu:
            if request.HasField("hostToDevice"):
                h2d = request.hostToDevice
                did = h2d.dstDeviceId.value
                addr = h2d.dstMemAddr.value

                if addr < 0x1000 or addr > 0x2000:
                    context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                    context.set_details("Memory address out of bounds")
                    return messages.MemcpyResponse()
                
                if did not in self.host_memory:
                    self.host_memory[did] = {}
                self.host_memory[did][addr] = h2d.hostSrcData
                return messages.MemcpyResponse(hostToDevice=messages.MemcpyHostToDeviceResponse(success=True))

            elif request.HasField("deviceToHost"):
                d2h = request.deviceToHost
                did = d2h.srcDeviceId.value
                addr = d2h.srcMemAddr.value
                
                if did not in self.host_memory or addr not in self.host_memory[did]:
                    context.set_code(grpc.StatusCode.INTERNAL)
                    context.set_details(f"DeviceToHost: no data at address 0x{addr:x}")
                    return messages.MemcpyResponse()
                
                data = self.host_memory[did][addr]
                return messages.MemcpyResponse(deviceToHost=messages.MemcpyDeviceToHostResponse(dstData=data))
            
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Invalid Memcpy request: must specify hostToDevice or deviceToHost")
            return messages.MemcpyResponse()
    
    def GroupStart(self, request, context):
        with self.mu:
            comm = self.communicators.get(request.commId)
            if not comm:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details("Communicator not found")
                return messages.GroupStartResponse()
            
        with comm.mu:
            comm.group_active = True
        return messages.GroupStartResponse(success=True)

    def GroupEnd(self, request, context):
        with self.mu:
            comm = self.communicators.get(request.commId)
            if not comm:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details("Communicator not found")
                return messages.GroupEndResponse()
        
        with comm.mu:
            comm.group_active = False
        return messages.GroupEndResponse(success=True)

    def AllReduceRing(self, request, context):
        with self.mu:
            comm = self.communicators.get(request.commId)
            if not comm:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details("Communicator not found")
                return messages.AllReduceRingResponse()

        with comm.mu:
            if comm.status == CommStatus.FAILED:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("Communicator is in FAILED state")
                return messages.AllReduceRingResponse()
            n = len(comm.devices)
            
        if n < 2:
            with comm.mu:
                comm.status = CommStatus.SUCCESS
            return messages.AllReduceRingResponse(success=True)
            
        original_total_bytes = request.count
        total_bytes = original_total_bytes
        remainder = total_bytes % n
        
        if remainder != 0:
            padding = n - remainder
            new_total_bytes = total_bytes + padding
            with self.mu:
                for d in comm.devices:
                    if d.device_id not in self.host_memory:
                        self.host_memory[d.device_id] = {}

                    data = self.host_memory[d.device_id].get(0x1000, b'')

                    if len(data) < original_total_bytes:
                        extended = bytearray(original_total_bytes)
                        extended[:len(data)] = data
                        data = bytes(extended)

                    extended = bytearray(new_total_bytes)
                    extended[:len(data)] = data
                    self.host_memory[d.device_id][0x1000] = bytes(extended)
            total_bytes = new_total_bytes

        segment_size = total_bytes // n

        for step in range(n - 1):
            err = self.all_reduce_ring_step(context, comm, n, total_bytes, segment_size, step, True)
            if err:
                with comm.mu:
                    comm.status = CommStatus.FAILED
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(str(err))
                return messages.AllReduceRingResponse()
        
        for step in range(n - 1):
            err = self.all_reduce_ring_step(context, comm, n, total_bytes, segment_size, step, False)
            if err:
                with comm.mu:
                    comm.status = CommStatus.FAILED
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(str(err))
                return messages.AllReduceRingResponse()

        if remainder != 0:
            with self.mu:
                for d in comm.devices:
                    data = self.host_memory[d.device_id][0x1000]
                    if len(data) > original_total_bytes:
                        self.host_memory[d.device_id][0x1000] = data[:original_total_bytes]
            
        with comm.mu:
            comm.status = CommStatus.SUCCESS

        return messages.AllReduceRingResponse(success=True)

    def all_reduce_ring_step(self, context, comm, n, total_bytes, segment_size, step, scatter_reduce):
        with comm.mu:
            devices = comm.devices
            
        err_ch = futures.Future()
        
        def run_step(d):
            try:
                rank = d.rank
                send_index = (rank - step + n) % n
                recv_index = (rank - step - 1 + n) % n
                
                send_offset = send_index * segment_size
                recv_offset = recv_index * segment_size

                next_rank = (rank + 1) % n
                prev_rank = (rank + n - 1) % n

                next_dev = None
                prev_dev = None
                for dd in devices:
                    if dd.rank == next_rank:
                        next_dev = dd
                    if dd.rank == prev_rank:
                        prev_dev = dd
                
                if next_dev is None or prev_dev is None:
                    raise Exception(f"rank {rank}: missing neighbors in ring")
                
                send_resp = d.client.BeginSend(messages.BeginSendRequest(
                    sendBuffAddr=messages.MemAddr(value=0x1000),
                    numBytes=segment_size,
                    dstRank=messages.Rank(value=next_rank),
                ))

                recv_resp = d.client.BeginReceive(messages.BeginReceiveRequest(
                    streamId=send_resp.streamId,
                    recvBuffAddr=messages.MemAddr(value=0x2000),
                    numBytes=segment_size,
                    srcRank=messages.Rank(value=prev_rank),
                ))
                if not recv_resp.initiated:
                    raise Exception(f"rank {rank}: BeginReceive failed or not initiated")

                with self.mu:
                    data = self.host_memory[d.device_id].get(0x1000)
                    if data is None:
                        raise Exception(f"rank {rank}: no data found at device {d.device_id} address 0x1000")
                    if len(data) < send_offset + segment_size:
                        raise Exception(f"rank {rank}: data too short: have {len(data)} bytes, need {send_offset + segment_size} for send segment")
                    
                    data_to_send = data[send_offset : send_offset + segment_size]

                stream = d.client.StreamSend()
                stream.send(messages.DataChunk(streamId=send_resp.streamId.value, data=data_to_send))
                stream.close()

                while True:
                    status_resp = d.client.GetStreamStatus(messages.GetStreamStatusRequest(streamId=send_resp.streamId))
                    if status_resp.status == messages.Status.SUCCESS:
                        break
                    elif status_resp.status == messages.Status.FAILED:
                        raise Exception(f"rank {rank}: stream failed")
                    time.sleep(0.05)
                
                d2h_req = messages.MemcpyRequest(
                    deviceToHost=messages.MemcpyDeviceToHostRequest(
                        srcDeviceId=messages.DeviceId(value=d.device_id),
                        srcMemAddr=messages.MemAddr(value=0x2000),
                        numBytes=segment_size,
                    )
                )

                resp = d.client.Memcpy(d2h_req)
                recv_data = resp.deviceToHost.dstData

                with self.mu:
                    if d.device_id not in self.host_memory:
                        self.host_memory[d.device_id] = {}
                    self.host_memory[d.device_id][0x2000] = recv_data

                    local_data = bytearray(self.host_memory[d.device_id][0x1000])

                    if len(recv_data) < segment_size:
                        raise Exception(f"rank {rank}: received data too short: have {len(recv_data)} bytes, need {segment_size}")

                    if scatter_reduce:
                        for i in range(int(segment_size)):
                            local_data[recv_offset + i] = (local_data[recv_offset + i] + recv_data[i]) % 256
                    else:
                        local_data[recv_offset : recv_offset + segment_size] = recv_data[:segment_size]

                    self.host_memory[d.device_id][0x1000] = bytes(local_data)
                
            except Exception as e:
                err_ch.set_exception(e)
                
        threads = [threading.Thread(target=run_step, args=(d,)) for d in devices]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        if err_ch.done():
            return err_ch.exception()
        return None

    def GetCommStatus(self, request, context):
        with self.mu:
            comm = self.communicators.get(request.commId)
            if not comm:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details("Communicator not found")
                return messages.GetCommStatusResponse()
        
        with comm.mu:
            status = {
                CommStatus.IN_PROGRESS: messages.Status.IN_PROGRESS,
                CommStatus.SUCCESS: messages.Status.SUCCESS,
                CommStatus.FAILED: messages.Status.FAILED,
            }.get(comm.status, messages.Status.FAILED)

        return messages.GetCommStatusResponse(status=status)

    def CommDestroy(self, request, context):
        with self.mu:
            if request.commId not in self.communicators:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details("Communicator not found")
                return messages.CommDestroyResponse()
            
            del self.communicators[request.commId]
            
        return messages.CommDestroyResponse(success=True)

    def NaiveAllReduce(self, request, context):
        with self.mu:
            comm = self.communicators.get(request.commId)
            if not comm:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details("Communicator not found")
                return messages.NaiveAllReduceResponse()
        
        with comm.mu:
            if comm.status == CommStatus.FAILED:
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details("Communicator is in FAILED state")
                return messages.NaiveAllReduceResponse()
            devices = comm.devices
        
        data_size = request.dataSize
        latency = request.latencyMs
        
        if not devices:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details("No devices available in the communicator")
            return messages.NaiveAllReduceResponse()

        initial_data = bytearray(data_size)
        for i in range(data_size):
            initial_data[i] = 1

        for device in devices:
            time.sleep(latency / 1000.0)
            h2d_req = messages.MemcpyRequest(
                hostToDevice=messages.MemcpyHostToDeviceRequest(
                    hostSrcData=initial_data,
                    dstDeviceId=messages.DeviceId(value=device.device_id),
                    dstMemAddr=messages.MemAddr(value=0x1000)
                )
            )
            device.client.Memcpy(h2d_req)
        
        start_time = time.time()
        gathered_data = [None] * len(devices)
        total_data_transferred = 0
        
        for i, device in enumerate(devices):
            time.sleep(latency / 1000.0)
            d2h_req = messages.MemcpyRequest(
                deviceToHost=messages.MemcpyDeviceToHostRequest(
                    srcDeviceId=messages.DeviceId(value=device.device_id),
                    srcMemAddr=messages.MemAddr(value=0x1000),
                    numBytes=data_size,
                )
            )
            resp = device.client.Memcpy(d2h_req)
            gathered_data[i] = resp.deviceToHost.dstData
            total_data_transferred += data_size

        reduced_data = bytearray(data_size)
        for data in gathered_data:
            for j in range(data_size):
                reduced_data[j] += data[j]
        
        for device in devices:
            time.sleep(latency / 1000.0)
            h2d_req = messages.MemcpyRequest(
                hostToDevice=messages.MemcpyHostToDeviceRequest(
                    hostSrcData=reduced_data,
                    dstDeviceId=messages.DeviceId(value=device.device_id),
                    dstMemAddr=messages.MemAddr(value=0x2000)
                )
            )
            device.client.Memcpy(h2d_req)
            total_data_transferred += data_size
        
        end_time = time.time()
        elapsed_time = int((end_time - start_time) * 1000)
        
        logging.info(f"Naive AllReduce completed: DataSize={data_size}, Latency={latency}ms, TotalTime={elapsed_time}ms, TotalDataTransferred={total_data_transferred} bytes")

        return messages.NaiveAllReduceResponse(
            success=True,
            totalTimeMs=elapsed_time,
            totalDataTransferred=total_data_transferred,
        )

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    services.add_GPUCoordinatorServicer_to_server(GPUCoordinatorServer(), server)
    server.add_insecure_port('[::]:50050')
    server.start()
    server.wait_for_termination()

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    serve()

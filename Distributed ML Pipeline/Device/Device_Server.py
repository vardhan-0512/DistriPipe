from concurrent import futures
import time
import logging
import threading

import grpc

import Protocols.Messages as messages
import Protocols.Services as services


from google.rpc import status_pb2
from google.protobuf.any_pb2 import Any

class StreamState:
    def __init__(self):
        self.sendBuffAddr = 0
        self.recvBuffAddr = 0
        self.count = 0
        self.srcRank = 0
        self.dstRank = 0
        self.status = messages.Status.IN_PROGRESS
        self.dataBuffer = b''
        self.initiatedSend = False
        self.initiatedRecv = False

class GPUDeviceServer(services.GPUDeviceServicer):
    def __init__(self, device_id, mem_size):
        self.mu = threading.Lock()
        self.device_id = device_id
        self.memory = {}
        self.mem_size = mem_size
        self.streams = {}
        self.next_stream_id = 1
        self.min_addr = 0x1000
        self.max_addr = 0x1000 + mem_size

    def GetDeviceMetadata(self, request, context):
        with self.mu:
            return messages.GetDeviceMetadataResponse(
                metadata=messages.DeviceMetadata(
                    deviceId=messages.DeviceId(value=self.device_id),
                    minMemAddr=messages.MemAddr(value=self.min_addr),
                    maxMemAddr=messages.MemAddr(value=self.max_addr)
                )
            )

    def BeginSend(self, request, context):
        with self.mu:
            stream_id = self.next_stream_id
            self.next_stream_id += 1

            st = StreamState()
            st.sendBuffAddr = request.sendBuffAddr.value
            st.count = request.numBytes
            st.dstRank = request.dstRank.value
            st.status = messages.Status.IN_PROGRESS
            st.initiatedSend = True
            
            self.streams[stream_id] = st

            return messages.BeginSendResponse(
                initiated=True,
                streamId=messages.StreamId(value=stream_id)
            )

    def BeginReceive(self, request, context):
        with self.mu:
            stream_id = request.streamId.value
            if stream_id not in self.streams:
                context.set_code(grpc.StatusCode.NOT_FOUND)
                context.set_details(f"unknown streamId {stream_id}")
                return messages.BeginReceiveResponse(initiated=False)

            str_state = self.streams[stream_id]

            if request.recvBuffAddr.value < self.min_addr or request.recvBuffAddr.value >= self.max_addr:
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(f"RecvBuffAddr 0x{request.recvBuffAddr.value:x} out of bounds")
                return messages.BeginReceiveResponse(initiated=False)
            
            str_state.recvBuffAddr = request.recvBuffAddr.value
            str_state.srcRank = request.srcRank.value
            str_state.initiatedRecv = True
            
            return messages.BeginReceiveResponse(initiated=True)

    def StreamSend(self, request_iterator, context):
        stream_id = None
        data_buffer = b''
        
        try:
            first_chunk = next(request_iterator)
        except StopIteration:
            return messages.StreamSendResponse(success=False)

        stream_id = first_chunk.streamId
        if not stream_id:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("no streamId in the first chunk")
            return messages.StreamSendResponse(success=False)

        with self.mu:
            if stream_id not in self.streams:
                return messages.StreamSendResponse(success=False)
            
            str_state = self.streams[stream_id]

            if not str_state.initiatedSend:
                str_state.status = messages.Status.FAILED
                return messages.StreamSendResponse(success=False)
            
            str_state.dataBuffer = first_chunk.data
        
        for chunk in request_iterator:
            with self.mu:
                str_state.dataBuffer += chunk.data

        with self.mu:
            if len(str_state.dataBuffer) != str_state.count:
                str_state.status = messages.Status.FAILED
                return messages.StreamSendResponse(success=False)

            if not str_state.initiatedRecv:
                str_state.status = messages.Status.FAILED
                return messages.StreamSendResponse(success=False)

            self.memory[str_state.recvBuffAddr] = str_state.dataBuffer
            str_state.status = messages.Status.SUCCESS
            return messages.StreamSendResponse(success=True)

    def GetStreamStatus(self, request, context):
        with self.mu:
            str_state = self.streams.get(request.streamId.value)
            if not str_state:
                return messages.GetStreamStatusResponse(status=messages.Status.FAILED)
            return messages.GetStreamStatusResponse(status=str_state.status)

    def Memcpy(self, request, context):
        with self.mu:
            if request.HasField("hostToDevice"):
                h2d = request.hostToDevice
                addr = h2d.dstMemAddr.value
                if addr < self.min_addr or addr >= self.max_addr:
                    context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                    context.set_details(f"HostToDevice: address 0x{addr:x} out of bounds")
                    return messages.MemcpyResponse()
                self.memory[addr] = h2d.hostSrcData
                return messages.MemcpyResponse(hostToDevice=messages.MemcpyHostToDeviceResponse(success=True))
            
            if request.HasField("deviceToHost"):
                d2h = request.deviceToHost
                addr = d2h.srcMemAddr.value
                if addr < self.min_addr or addr >= self.max_addr:
                    context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                    context.set_details(f"DeviceToHost: address 0x{addr:x} out of bounds")
                    return messages.MemcpyResponse()
                
                data = self.memory.get(addr)
                if data is None:
                    context.set_code(grpc.StatusCode.INTERNAL)
                    context.set_details(f"DeviceToHost: no data at address 0x{addr:x}")
                    return messages.MemcpyResponse()
                return messages.MemcpyResponse(deviceToHost=messages.MemcpyDeviceToHostResponse(dstData=data))

            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Invalid Memcpy request: specify hostToDevice or deviceToHost")
            return messages.MemcpyResponse()


def serve(device_id, mem_size):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    services.add_GPUDeviceServicer_to_server(GPUDeviceServer(device_id, mem_size), server)
    server.add_insecure_port('[::]:50051')
    server.start()
    server.wait_for_termination()


if __name__ == '__main__':
    logging.basicConfig()
    serve(1, 1024 * 1024)


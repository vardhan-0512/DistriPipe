import unittest
import grpc
from unittest.mock import Mock

import Protocols.Messages as messages
import Protocols.Services as services
import Device.Device_Server as gpu_device_server

from gpu_device_server import GPUDeviceServer, StreamState

class MockStreamSendServer(Mock):
    def __init__(self, chunks, ctx):
        super().__init__()
        self.chunks = chunks
        self.i = 0
        self.ctx = ctx
    
    def Recv(self):
        if self.i >= len(self.chunks):
            raise StopIteration
        chunk = self.chunks[self.i]
        self.i += 1
        return chunk

    def RecvMsg(self, v):
        pass

    def SendAndClose(self, resp):
        if not resp.success:
            raise grpc.RpcError(grpc.StatusCode.INTERNAL, "stream send failed")
        return None

    def __iter__(self):
        return self
    
    def __next__(self):
        try:
            return self.Recv()
        except StopIteration:
            raise grpc.RpcError(grpc.StatusCode.INVALID_ARGUMENT, "EOF")

def TestGetDeviceMetadata():
    server = GPUDeviceServer(1001, 1024 * 1024)
    resp = server.GetDeviceMetadata(Mock(), messages.GetDeviceMetadataRequest())
    assert resp.metadata.deviceId.value == 1001
    assert resp.metadata.minMemAddr.value == 0x1000
    assert resp.metadata.maxMemAddr.value == 0x101000

def TestBeginSend():
    server = GPUDeviceServer(1001, 1024 * 1024)
    request = messages.BeginSendRequest(
        sendBuffAddr=messages.MemAddr(value=0x1000),
        numBytes=64,
        dstRank=messages.Rank(value=1)
    )
    resp = server.BeginSend(request, Mock())
    assert resp.streamId and resp.streamId.value != 0

def TestBeginReceive():
    server = GPUDeviceServer(1001, 1024 * 1024)
    with server.mu:
        server.streams[1] = StreamState()
        server.streams[1].sendBuffAddr = 0x1000
        server.streams[1].count = 64
        server.streams[1].dstRank = 1
        server.streams[1].status = messages.Status.IN_PROGRESS

    request = messages.BeginReceiveRequest(
        streamId=messages.StreamId(value=1),
        recvBuffAddr=messages.MemAddr(value=0x2000),
        numBytes=64,
        srcRank=messages.Rank(value=0)
    )
    resp = server.BeginReceive(request, Mock())
    assert resp.initiated == True

def TestStreamSend():
    server = GPUDeviceServer(1001, 1024 * 1024)
    
    stream = MockStreamSendServer(
        chunks=[
            messages.DataChunk(streamId=1, data=b"chunk1"),
            messages.DataChunk(streamId=1, data=b"chunk2"),
        ],
        ctx=Mock()
    )

    with server.mu:
        server.streams[1] = StreamState()
        server.streams[1].sendBuffAddr = 0x1000
        server.streams[1].recvBuffAddr = 0x2000
        server.streams[1].count = 12
        server.streams[1].srcRank = 0
        server.streams[1].dstRank = 1
        server.streams[1].status = messages.Status.IN_PROGRESS
        server.streams[1].initiatedSend = True
        server.streams[1].initiatedRecv = True

    resp = server.StreamSend(stream, Mock())
    
    with server.mu:
        data = server.memory[0x2000]
        expected = b"chunk1chunk2"
        assert data == expected

def TestGetStreamStatus():
    server = GPUDeviceServer(1001, 1024 * 1024)

    with server.mu:
        server.streams[1] = StreamState()
        server.streams[1].status = messages.Status.IN_PROGRESS

    resp = server.GetStreamStatus(messages.GetStreamStatusRequest(streamId=messages.StreamId(value=1)), Mock())
    assert resp.status == messages.Status.IN_PROGRESS

import grpc
from concurrent import futures
import logging
import time

import Protocols.Messages as messages
import Protocols.Services as services
import Coordinator.Coordinator_Server as gpu_coordinator_server

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    coord_server = gpu_coordinator_server.GPUCoordinatorServer()
    services.add_GPUCoordinatorServicer_to_server(coord_server, server)
    server.add_insecure_port('localhost:50051')
    server.start()
    server.wait_for_termination()

if __name__ == '__main__':
    logging.basicConfig()
    serve()

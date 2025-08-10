import grpc
from concurrent import futures
import logging
import time
import threading

import Protocols.Messages as messages
import Protocols.Services as services
import Device.Device_Server as gpu_device_server

def serve_device(port, device_id):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    # Register the GPUDevice service with the server
    services.add_GPUDeviceServicer_to_server(
        gpu_device_server.GPUDeviceServer(device_id, 0x3000),
        server
    )
    server.add_insecure_port(f'localhost:{port}')
    server.start()
    logging.info(f"GPU Device server listening on port {port} with device ID {device_id}")
    server.wait_for_termination()

def main():
    ports = ["5003", "5004", "5005"]
    threads = []
    for i, port in enumerate(ports):
        device_id = i + 1
        thread = threading.Thread(target=serve_device, args=(port, device_id))
        threads.append(thread)
        thread.start()
    
    try:
        while True:
            time.sleep(86400)
    except KeyboardInterrupt:
        for thread in threads:
            thread.join()

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()

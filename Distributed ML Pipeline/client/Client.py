import grpc
import struct
import gzip
import os
import math
import random
import time
import sys
from tqdm import tqdm
import numpy as np
import logging

import Protocols.Messages as messages
import Protocols.Services as services

batchSize = 64
inputSize = 784
hiddenSize = 128
outputSize = 10
learningRate = 0.01
numEpochs = 10
gradientMemAddr = 0x1000
weightMemAddr = 0x2000
dataMemAddr = 0x3000
labelMemAddr = 0x4000

class MLP:
    def __init__(self):
        random.seed(time.time_ns())
        init_weights = lambda size: [(random.random() - 0.5) * 0.1 for _ in range(size)]
        self.weights1 = init_weights(inputSize * hiddenSize)
        self.bias1 = init_weights(hiddenSize)
        self.weights2 = init_weights(hiddenSize * outputSize)
        self.bias2 = init_weights(outputSize)

class CNN:
    def __init__(self):
        import random
        random.seed()
        self.conv1_weights = [(random.random() - 0.5) * 0.1 for _ in range(16 * 1 * 3 * 3)]
        self.conv1_bias = [(random.random() - 0.5) * 0.1 for _ in range(16)]
        self.conv2_weights = [(random.random() - 0.5) * 0.1 for _ in range(32 * 16 * 3 * 3)]
        self.conv2_bias = [(random.random() - 0.5) * 0.1 for _ in range(32)]
        self.fc1_weights = [(random.random() - 0.5) * 0.1 for _ in range(32 * 5 * 5 * 128)]
        self.fc1_bias = [(random.random() - 0.5) * 0.1 for _ in range(128)]
        self.fc2_weights = [(random.random() - 0.5) * 0.1 for _ in range(128 * 10)]
        self.fc2_bias = [(random.random() - 0.5) * 0.1 for _ in range(10)]


class LSTM:
    def __init__(self, input_size=28, hidden_size=128, output_size=10):
        import random
        random.seed()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Input gate weights
        self.W_i = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * input_size)]
        self.U_i = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * hidden_size)]
        self.b_i = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size)]

        # Forget gate weights
        self.W_f = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * input_size)]
        self.U_f = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * hidden_size)]
        self.b_f = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size)]

        # Output gate weights
        self.W_o = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * input_size)]
        self.U_o = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * hidden_size)]
        self.b_o = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size)]

        # Candidate cell state weights
        self.W_c = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * input_size)]
        self.U_c = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * hidden_size)]
        self.b_c = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size)]

        # Output layer weights
        self.V = [(random.random() - 0.5) * 0.1 for _ in range(hidden_size * output_size)]
        self.b_v = [(random.random() - 0.5) * 0.1 for _ in range(output_size)]




def floats_to_bytes(floats):
    return struct.pack(f'<{len(floats)}f', *floats)

def bytes_to_floats(b):
    return struct.unpack(f'<{len(b) // 4}f', b)

def softmax(logits):
    max_logit = max(logits)
    exp_logits = [math.exp(v - max_logit) for v in logits]
    sum_exp = sum(exp_logits)
    return [exp_v / sum_exp for exp_v in exp_logits]

def relu(x):
    return [max(0.0, v) for v in x]

def relu_backward(dout, x):
    return [d if v > 0 else 0 for d, v in zip(dout, x)]

def forward_pass(mlp, inputs):
    z1 = [0.0] * (batchSize * hiddenSize)
    for b in range(batchSize):
        for h in range(hiddenSize):
            sum_val = mlp.bias1[h]
            for i in range(inputSize):
                sum_val += inputs[b * inputSize + i] * mlp.weights1[i * hiddenSize + h]
            z1[b * hiddenSize + h] = sum_val

    hidden = relu(z1)

    logits = [0.0] * (batchSize * outputSize)
    for b in range(batchSize):
        for o in range(outputSize):
            sum_val = mlp.bias2[o]
            for h in range(hiddenSize):
                sum_val += hidden[b * hiddenSize + h] * mlp.weights2[h * outputSize + o]
            logits[b * outputSize + o] = sum_val
    return logits, hidden, z1

def backward_pass(mlp, inputs, hidden, z1, logits, labels):
    loss = 0.0
    d_logits = [0.0] * len(logits)
    
    for b in range(batchSize):
        start = b * outputSize
        sub_logits = logits[start : start + outputSize]
        probs = softmax(sub_logits)
        
        for c in range(outputSize):
            if labels[start + c] > 0:
                loss -= math.log(probs[c] + 1e-10)
            d_logits[start + c] = probs[c] - labels[start + c]
    
    loss /= batchSize
    
    scale = 1.0 / float(batchSize)
    d_logits = [d * scale for d in d_logits]

    dW2 = [0.0] * (hiddenSize * outputSize)
    dB2 = [0.0] * outputSize
    for b in range(batchSize):
        for o in range(outputSize):
            dB2[o] += d_logits[b * outputSize + o]
            for h in range(hiddenSize):
                dW2[h * outputSize + o] += hidden[b * hiddenSize + h] * d_logits[b * outputSize + o]

    d_hidden = [0.0] * len(hidden)
    for b in range(batchSize):
        for h in range(hiddenSize):
            sum_val = 0.0
            for o in range(outputSize):
                sum_val += d_logits[b * outputSize + o] * mlp.weights2[h * outputSize + o]
            d_hidden[b * hiddenSize + h] = sum_val

    d_hidden = relu_backward(d_hidden, z1)

    dW1 = [0.0] * (inputSize * hiddenSize)
    dB1 = [0.0] * hiddenSize
    for b in range(batchSize):
        for h in range(hiddenSize):
            dB1[h] += d_hidden[b * hiddenSize + h]
            for i in range(inputSize):
                dW1[i * hiddenSize + h] += inputs[b * inputSize + i] * d_hidden[b * hiddenSize + h]
    
    return dW1, dB1, dW2, dB2, loss

def copy_weights_to_device(device_client, device_id, mlp):
    all_weights = mlp.weights1 + mlp.bias1 + mlp.weights2 + mlp.bias2
    _, err = device_client.Memcpy(messages.MemcpyRequest(
        hostToDevice=messages.MemcpyHostToDeviceRequest(
            hostSrcData=floats_to_bytes(all_weights),
            dstDeviceId=messages.DeviceId(value=device_id),
            dstMemAddr=messages.MemAddr(value=weightMemAddr),
        )
    ))
    if err is not None:
        raise Exception(f"Failed to copy weights to device {device_id}: {err}")

def copy_gradients_to_device(device_clients, grads):
    for i, dev in enumerate(device_clients):
        _, err = dev.Memcpy(messages.MemcpyRequest(
            hostToDevice=messages.MemcpyHostToDeviceRequest(
                hostSrcData=floats_to_bytes(grads),
                dstDeviceId=messages.DeviceId(value=i + 1),
                dstMemAddr=messages.MemAddr(value=gradientMemAddr),
            )
        ))
        if err is not None:
            raise Exception(f"Failed to send gradients to device {i+1}: {err}")

def retrieve_gradients_from_device(device_clients, grad_size):
    dev = device_clients[0]
    resp, err = dev.Memcpy(messages.MemcpyRequest(
        deviceToHost=messages.MemcpyDeviceToHostRequest(
            srcDeviceId=messages.DeviceId(value=1),
            srcMemAddr=messages.MemAddr(value=gradientMemAddr),
            numBytes=grad_size * 4,
        )
    ))
    if err is not None:
        raise Exception(f"Failed to retrieve gradients from device: {err}")
    return bytes_to_floats(resp.deviceToHost.dstData)

def update_weights(mlp, dW1, dB1, dW2, dB2):
    for i in range(len(mlp.weights1)):
        mlp.weights1[i] -= learningRate * dW1[i]
    for i in range(len(mlp.bias1)):
        mlp.bias1[i] -= learningRate * dB1[i]
    for i in range(len(mlp.weights2)):
        mlp.weights2[i] -= learningRate * dW2[i]
    for i in range(len(mlp.bias2)):
        mlp.bias2[i] -= learningRate * dB2[i]

def load_mnist_images(path):
    with gzip.open(path, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        if magic != 2051:
            raise Exception(f"Invalid magic number for images: {magic}")
        image_size = rows * cols
        images_bytes = f.read(num_images * image_size)
    
    images = [float(b) / 255.0 for b in images_bytes]
    return images, num_images

def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        if magic != 2049:
            raise Exception(f"Invalid magic number for labels: {magic}")
        labels_bytes = f.read(num_labels)
    
    float_labels = [0.0] * (num_labels * outputSize)
    for i, label in enumerate(labels_bytes):
        float_labels[i * outputSize + label] = 1.0
    
    return float_labels, num_labels

def compute_accuracy(logits, labels):
    correct = 0
    for b in range(batchSize):
        start = b * outputSize
        sub_logits = logits[start : start + outputSize]
        
        pred_class = np.argmax(sub_logits)

        true_label_slice = labels[start : start + outputSize]
        true_class = np.argmax(true_label_slice)
        
        if true_class == pred_class:
            correct += 1
    return correct

def train_epoch(client, device_clients, mlp, train_data, train_labels, comm_id):
    total_batches = len(train_data) // (batchSize * inputSize)
    
    with tqdm(total=total_batches, desc=f"Training Batches") as pbar:
        total_loss = 0.0
        total_correct = 0
        total_samples = total_batches * batchSize

        for batch in range(total_batches):
            start = batch * batchSize * inputSize
            batch_data = train_data[start : start + batchSize * inputSize]

            label_start = batch * batchSize * outputSize
            batch_labels = train_labels[label_start : label_start + batchSize * outputSize]
            
            logits, hidden, z1 = forward_pass(mlp, batch_data)
            dW1, dB1, dW2, dB2, loss = backward_pass(mlp, batch_data, hidden, z1, logits, batch_labels)
            total_loss += loss

            batch_logits = list(logits)
            for b in range(batchSize):
                sub = batch_logits[b * outputSize : b * outputSize + outputSize]
                softmax(sub)
            correct = compute_accuracy(batch_logits, batch_labels)
            total_correct += correct

            all_grads = dW1 + dB1 + dW2 + dB2
            copy_gradients_to_device(device_clients, all_grads)

            client.AllReduceRing(messages.AllReduceRingRequest(
                commId=comm_id,
                count=len(all_grads) * 4,
            ))
            
            agg_grads = retrieve_gradients_from_device(device_clients, len(all_grads))
            offset = 0
            dW1_agg = agg_grads[offset : offset + len(dW1)]
            offset += len(dW1)
            dB1_agg = agg_grads[offset : offset + len(dB1)]
            offset += len(dB1)
            dW2_agg = agg_grads[offset : offset + len(dW2)]
            offset += len(dW2)
            dB2_agg = agg_grads[offset : offset + len(dB2)]

            update_weights(mlp, dW1_agg, dB1_agg, dW2_agg, dB2_agg)

            for i, dev in enumerate(device_clients):
                copy_weights_to_device(dev, i + 1, mlp)

            pbar.update(1)

    avg_loss = total_loss / total_batches
    accuracy = (total_correct / total_samples) * 100.0
    logging.info(f"Epoch complete: Avg Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

def test_model(mlp, test_data, test_labels):
    total_test_batches = len(test_data) // (batchSize * inputSize)

    with tqdm(total=total_test_batches, desc="Testing Batches") as pbar:
        total_correct_test = 0
        total_test_samples = total_test_batches * batchSize

        for batch in range(total_test_batches):
            start = batch * batchSize * inputSize
            batch_data = test_data[start : start + batchSize * inputSize]

            label_start = batch * batchSize * outputSize
            batch_labels = test_labels[label_start : label_start + batchSize * outputSize]
            
            logits, _, _ = forward_pass(mlp, batch_data)
            
            batch_logits = list(logits)
            for b in range(batchSize):
                sub = batch_logits[b * outputSize : b * outputSize + outputSize]
                softmax(sub)
            correct = compute_accuracy(batch_logits, batch_labels)
            total_correct_test += correct

            pbar.update(1)

    test_accuracy = (total_correct_test / total_test_samples) * 100.0
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")

def connect_to_device_servers(addresses):
    device_clients = []
    for addr in addresses:
        conn = grpc.insecure_channel(addr)
        device_clients.append(services.GPUDeviceStub(conn))
    return device_clients

def main():
    coordinator_addr = "localhost:50051"
    conn = grpc.insecure_channel(coordinator_addr)
    client = services.GPUCoordinatorStub(conn)
    
    device_addresses = ["localhost:5003", "localhost:5004", "localhost:5005"]
    device_clients = connect_to_device_servers(device_addresses)
    
    init_resp = client.CommInit(messages.CommInitRequest(
        numDevices=len(device_addresses),
        deviceAddresses=device_addresses,
    ))
    comm_id = init_resp.commId

    mlp = MLP()

    train_images_path = "data/train-images-idx3-ubyte.gz"
    train_labels_path = "data/train-labels-idx1-ubyte.gz"
    test_images_path = "data/t10k-images-idx3-ubyte.gz"
    test_labels_path = "data/t10k-labels-idx1-ubyte.gz"
    
    train_images, num_train_images = load_mnist_images(train_images_path)
    train_labels, num_train_labels = load_mnist_labels(train_labels_path)

    if num_train_images != num_train_labels:
        raise Exception("Train images and labels count mismatch")
    
    print(f"Loaded {num_train_images} training samples")

    test_images, num_test_images = load_mnist_images(test_images_path)
    test_labels, num_test_labels = load_mnist_labels(test_labels_path)

    if num_test_images != num_test_labels:
        raise Exception("Test images and labels count mismatch")
    
    print(f"Loaded {num_test_images} test samples")

    train_data = train_images
    train_set_labels = train_labels

    for i, dev in enumerate(device_clients):
        copy_weights_to_device(dev, i + 1, mlp)

    logging.info("Starting MLP training...")
    for epoch in range(1, numEpochs + 1):
        train_epoch(client, device_clients, mlp, train_data, train_set_labels, comm_id)

    logging.info("Training complete.")

    test_model(mlp, test_images, test_labels)

    client.CommDestroy(messages.CommDestroyRequest(commId=comm_id))

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    main()

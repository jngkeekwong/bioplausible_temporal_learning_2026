import numpy as np
import torch
from torch import Tensor as tensor
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def create_dataloader(X_train, Y_train, X_test, Y_test, n_back=1, batch_size=1):

    # Optionally prepare data for tBPTT with 'n_back' time steps (where n_back=1 means tBPTT1)
    if n_back > 1:
        X_train = torch.stack([X_train[i:i+n_back] for i in range(len(X_train)-n_back+1)])
        Y_train = Y_train[n_back-1:]
        X_test = torch.stack([X_test[i:i+n_back] for i in range(len(X_test)-n_back+1)])
        Y_test = Y_test[n_back-1:]

    # Prepare dataloaders
    trainingdataset = TensorDataset(X_train, Y_train)
    train_loader = DataLoader(dataset=trainingdataset, batch_size=batch_size, shuffle=False)
    testdataset = TensorDataset(X_test, Y_test)
    test_loader = DataLoader(dataset=testdataset, batch_size=batch_size, shuffle=False)

    return {
        'train_loader': train_loader,
        'test_loader': test_loader,
        'X_train': X_train,
        'Y_train': Y_train,
        'X_test': X_test,
        'Y_test': Y_test,
        'input_size': X_train.shape[-1],
        'output_size': Y_train.shape[-1]
    }


def train_test_split(X, Y, train_size=1000, batch_size=1):

    trainingdataset = TensorDataset(X[:train_size], Y[:train_size])
    train_loader = DataLoader(dataset=trainingdataset, batch_size=batch_size, shuffle=False)

    testdataset = TensorDataset(X[train_size:], Y[train_size:])
    test_loader = DataLoader(dataset=testdataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def create_dataset(states, n_back, one_hot=True):
    """
    Get input and output 
    """
    if one_hot:
        states = F.one_hot(torch.from_numpy(states))
        states = tensor.numpy(states)

        x = [] # State sequences
        y = [] # Next states
        for i in range(0, len(states) - n_back):
            x.append(states[i:i+n_back, :].copy())
            y.append(states[i+n_back, :].copy())
    else:
        x = [] # State-action sequences
        y = [] # Next states
        for i in range(0, len(states) - n_back):
            x.append(states[i:i+n_back, ].copy())
            y.append(states[i+n_back, ].copy())
        
    X = tensor.float(torch.from_numpy(np.stack(x)))
    Y = tensor.float(torch.from_numpy(np.stack(y)))

    return X, Y


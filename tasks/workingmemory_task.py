import numpy as np
import torch
from src.dataset import create_dataloader


def setup_delayed_xor_task(n_train=1000, n_test=1000, k=2, n_back=1, batch_size=1, one_hot=True):
    """
    Set up delayed XOR task where output at time t depends on inputs at t-1 and t-k.
    If one_hot=True, both inputs and targets are one-hot encoded.
    Returns:
        dict: Contains train_loader, test_loader, X_test, Y_test, input_size, output_size
    """
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")

    def generate_delayed_xor_trial(n_samples):
        # Generate random binary inputs
        x = np.random.randint(0, 2, size=n_samples)
        
        # Compute XOR with delay: y[t] = x[t-1] XOR x[t-k]
        # Pad the initial undefined values with 0
        y = np.zeros(n_samples)
        for t in range(max(1, k), n_samples):
            y[t] = x[t-1] ^ x[t-k]
        y = y.astype(int)
        
        if one_hot:
            x = np.eye(2)[x]
            y = np.eye(2)[y]
            return torch.tensor(x).float(), torch.tensor(y).float()
        
        else:
            X = torch.tensor([[val] for val in x], dtype=torch.float32)
            Y = torch.tensor([[val] for val in y], dtype=torch.float32)
            return X, Y
    
    X_train, Y_train = generate_delayed_xor_trial(n_train)
    X_test, Y_test = generate_delayed_xor_trial(n_test)

    if n_back == 1:
        task_dict1 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=n_back, batch_size=batch_size)
        return task_dict1
    else:
        task_dict1 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=1, batch_size=batch_size)
        task_dict2 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=2, batch_size=batch_size)
        task_dict3 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=3, batch_size=batch_size)
        return task_dict1, task_dict2, task_dict3


def setup_delayed_parity_task(n_train=1000, n_test=1000, n_prev=3, n_back=1, batch_size=1, one_hot=True, start_prev=True):
    """
    Delayed parity task:
    If start_prev=True:
        y[t] = XOR(x[t-n_prev], ..., x[t-1]) for t >= n_prev.
        y[0:n_prev] = 0.
    If start_prev=False:
        y[t] = XOR(x[t-n_prev+1], ..., x[t]) for t >= n_prev - 1.
        y[0:n_prev-1] = 0.
    """
    if n_prev < 1:
        raise ValueError("n_prev must be >= 1")

    def generate_delayed_parity_trial(n_samples):
        x = np.random.randint(0, 2, size=n_samples, dtype=int)
        y = np.zeros(n_samples, dtype=int)

        if start_prev:
            for t in range(n_prev, n_samples):
                y[t] = np.bitwise_xor.reduce(x[t - n_prev:t])
        else:
            for t in range(n_prev - 1, n_samples):
                y[t] = np.bitwise_xor.reduce(x[t - n_prev + 1:t + 1])

        if one_hot:
            X = torch.tensor(np.eye(2)[x], dtype=torch.float32)           # [T, 2]
            Y = torch.tensor(np.eye(2)[y], dtype=torch.float32)           # [T, 2]
        else:
            X = torch.tensor(x[:, None], dtype=torch.float32)             # [T, 1]
            Y = torch.tensor(y[:, None], dtype=torch.float32)             # [T, 1]

        return X, Y

    X_train, Y_train = generate_delayed_parity_trial(n_train)
    X_test, Y_test = generate_delayed_parity_trial(n_test)

    if n_back == 1:
        task_dict1 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=n_back, batch_size=batch_size)
        return task_dict1
    else:
        task_dict1 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=1, batch_size=batch_size)
        task_dict2 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=2, batch_size=batch_size)
        task_dict3 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=3, batch_size=batch_size)
        task_dict4 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=4, batch_size=batch_size)
        task_dict5 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=5, batch_size=batch_size)
        return task_dict1, task_dict2, task_dict3, task_dict4, task_dict5


def setup_distractor_task(n_train=1000, n_test=1000, n_back=1, batch_size=1, one_hot=True, distractor_type='normal', distractor_strength=5):
    """
    Set up distractor task where a cue is followed by noise, then the cue repeats.
    Model must reproduce the original cue after the distractor.       
    Returns:
        dict: Contains train_loader, test_loader, X_test, Y_test, input_size, output_size
    """
    def generate_distractor_trial(n_trials):
        x, y = [], []
        
        for _ in range(n_trials):
            # Cue at time t
            cue_idx = np.random.randint(0, 2)  # Class index for target encoding
            cue = cue_idx  # Signal value for the input channel
            # cue = -1.0 if cue_idx == 0 else 1.0  # Set to -1/+1 instead of 0/1
            x.append([cue, 0.0])
            y.append(2)  # No response            
    
            # Heavy distractor/noise at time t+1
            if distractor_type == 'same':
                distractor = np.random.randint(0, 2)
            elif distractor_type == 'opposite':
                distractor = -cue * distractor_strength
            elif distractor_type == 'normal':
                distractor = np.random.normal(0, distractor_strength)
            x.append([distractor, 0.0])
            y.append(2)  # No response
                        
            # Cue repeats at time t+2
            x.append([0.0, 1.0])    # 'Go' signal
            y.append(cue_idx)  # Reproduce the original cue class
        
        if one_hot:
            return (
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(np.eye(3)[y], dtype=torch.float32),
            )
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32).unsqueeze(-1),
        )

    X_train, Y_train = generate_distractor_trial(n_train)
    X_test, Y_test = generate_distractor_trial(n_test)

    if n_back == 1:
        task_dict1 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=n_back, batch_size=batch_size)
        return task_dict1
    else:
        task_dict1 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=1, batch_size=batch_size)
        task_dict2 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=2, batch_size=batch_size)
        task_dict3 = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=3, batch_size=batch_size)
        return task_dict1, task_dict2, task_dict3


def setup_dms_task(n_train=1000, n_test=1000, delay_min=1, delay_max=5, int_min=1, int_max=3, n_back=1, batch_size=1):
    """
    Set up DMS task.       
    Returns:
        dict: Contains train_loader, test_loader, X_test, Y_test, input_size, output_size
    """
    def generate_dms_trial(n_trials=100, delay_min=1, delay_max=5, int_min=1, int_max=3):
        """
        Function to generate single DMS trials with variable delay and inter-trial interval (ITI).
        """
        inputs, targets = [], []        # Build input sequence    

        for _ in range(n_trials):
            
            sample = np.random.randint(0, 2)                    # Sample cue (0 or 1)
            delay = np.random.randint(delay_min, delay_max + 1) # Random delay length
            interval = np.random.randint(int_min, int_max + 1)  # Random ITI length
            
            # Initial cue
            inputs.append(sample)   # Sample cue
            targets.append(2)       # Output no response
            
            for _ in range(delay):  # Delay period: both input and output no response
                inputs.append(2)
                targets.append(2)
            
            # Go signal
            inputs.append(3)        # Distinct "go" signal
            targets.append(sample)  # Output the remembered sample

            for _ in range(interval):  # ITI period: both input and output no response
                inputs.append(2)
                targets.append(2)

        # Convert to one-hot encodings
        inputs_onehot = np.eye(4)[inputs]  # 4 possible inputs: 0, 1, 2 (blank), 3 (go)
        targets_onehot = np.eye(3)[targets]  # 3 possible targets: 0, 1, 2 (no response)
        
        return torch.tensor(inputs_onehot).float(), torch.tensor(targets_onehot).float()

    X_train, Y_train = generate_dms_trial(n_trials=n_train, delay_min=delay_min, delay_max=delay_max, int_min=int_min, int_max=int_max)
    X_test, Y_test = generate_dms_trial(n_trials=n_test, delay_min=delay_min, delay_max=delay_max, int_min=int_min, int_max=int_max)

    task_dict = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=n_back, batch_size=batch_size)

    return task_dict

import matplotlib.pyplot as plt
import numpy as np
import torch
from src.dataset import create_dataloader


def setup_alternating_state_task(n_train=1000, n_test=1000, n_states=2, n_consecutive=4, n_back=1, batch_size=1):
    """
    Set up alternating state task.       
    Returns:
        dict: Contains train_loader, test_loader, X_test, Y_test, input_size, output_size
    """
    def generate_alternating_state_trial(n_samples, n_states, n_consecutive):
        x = np.tile([0] * n_consecutive + [1] * n_consecutive, 
                n_samples // (n_consecutive * n_states))
        y = np.roll(x, -1)  # Shift y by 1
        X = torch.tensor([x, 1 - x], dtype=torch.float32).T
        Y = torch.tensor([y, 1 - y], dtype=torch.float32).T
        return X, Y

    X_train, Y_train = generate_alternating_state_trial(n_train, n_states, n_consecutive)
    X_test, Y_test = generate_alternating_state_trial(n_test, n_states, n_consecutive)

    task_dict = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=n_back, batch_size=batch_size)

    return task_dict


def setup_path_integration_task(n_train=1000, n_test=1000, velocity_std=1.0, initial_position=0.0, dt=1.0, n_back=1, batch_size=1, plot=False):
    """
    Set up a simple 1D path integration task.
    Input at each time step is velocity and target is the updated position.
    Returns:
        dict: Contains train_loader, test_loader, X_test, Y_test, input_size, output_size
    """
    def generate_path_integration_trial(n_samples):
        velocities = np.random.normal(loc=0.0, scale=velocity_std, size=n_samples)
        positions = initial_position + np.cumsum(velocities * dt)

        X = torch.from_numpy(velocities.astype(np.float32))[:, None]
        Y = torch.from_numpy(positions.astype(np.float32))[:, None]

        return X, Y

    X_train, Y_train = generate_path_integration_trial(n_train)
    X_test, Y_test = generate_path_integration_trial(n_test)

    task_dict = create_dataloader(X_train, Y_train, X_test, Y_test, n_back=n_back, batch_size=batch_size)

    if plot:
        plt.plot(X_test.flatten().numpy(), label='Velocity')
        plt.plot(Y_test.flatten().numpy(), label='Position')
        plt.legend()
        plt.show()

    return task_dict



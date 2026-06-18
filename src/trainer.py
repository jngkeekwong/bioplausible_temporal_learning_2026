from tqdm import tqdm
from contextlib import nullcontext
import os
import numpy as np
import torch
import torch.nn as nn
from models.models import RNN


def train_RNN(dataloader, model, loss_fn, optimizer, epochs=1, loss_state=None, save_model=True, save_path=None, show_progress=True):
    
    if save_path is None:
        save_path = os.path.join("..", "intermediate", "model_temp.pth")

    epoch_losses = []
    min_loss = float('inf')  # Initialise minimum loss to infinity

    for epoch in range(epochs):
        epoch_loss = 0
        model.train()
        model.init_hidden() 
 
        with tqdm(total=len(dataloader.dataset)) if show_progress else nullcontext() as pbar:
            for i, (x, y_true) in enumerate(dataloader):

                # Adjust shape for PyTorch RNNs (when using tBPTT1)
                if isinstance(model, RNN) and (model.n_back == 1):
                    x = x.unsqueeze(1)  # Add sequence dimension

                # Forward pass
                if getattr(model, "dual_input", False):
                    if i == 0:
                        x2 = torch.zeros_like(y_true)  # Initialize second input to zeros for first iteration
                    x = torch.cat([x, x2], dim=-1)
                    x2 = y_true.clone().detach()  # Use previous output as second input for next iteration
                y_pred, _ = model(x)
                loss = loss_fn(y_pred, y_true)
                
                # Backward and optimize               
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Update the hidden state
                model.h_prev = model.h.clone().detach()
                if model.reset_hidden:
                    model.init_hidden()  # Reset hidden state at each time step

                # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
                if loss_state is None or torch.all(x[-1, -1, :] == torch.tensor(loss_state)).item():
                    # Accumulate loss across epoch
                    epoch_loss += loss.item()

                # Update progress bar
                if show_progress:
                    pbar.set_postfix({'epoch': epoch, 'loss': f"{epoch_loss:.4f}"})
                    pbar.update(1)
            
            # Collect losses
            epoch_losses.append(epoch_loss)

            # Check if the current epoch loss is the minimum
            if epoch_loss < min_loss:
                min_loss = epoch_loss
                if save_model:
                    torch.save(model.state_dict(), save_path)
                # print(f"Epoch {epoch}: New minimum loss {min_loss:.4f}. Model saved to {save_path}.")
    
    # Load the best model at the end
    if save_model:
        model.load_state_dict(torch.load(save_path))
        print(f"Model loaded from {save_path} with minimum loss {min_loss:.4f}.")
    
    return epoch_losses, min_loss


def train_RNN_eprop(dataloader, model, lr, epochs=1, loss_state=None, verify=False, save_model=True, save_path=None, show_progress=True):
    
    if save_path is None:
        save_path = os.path.join("..", "intermediate", "model_temp.pth")

    epoch_losses = []
    min_loss = float('inf')         # Initialise minimum loss to infinity

    for epoch in range(epochs):
        epoch_loss = 0    
        model.train()
        model.init_hidden()

        with tqdm(total=len(dataloader.dataset)) if show_progress else nullcontext() as pbar:
            for i, (x, y_true) in enumerate(dataloader):

                # Forward pass and compute loss
                with torch.no_grad() if not verify else nullcontext():
                    y_pred, _ = model(x)
                    err = y_pred - y_true
                    loss = 0.5 * torch.mean(err**2)
                
                # Update weights (optionally check whether gradients correct)
                if verify and epoch == 0 and i == 1:        # Run on 2nd iteration (i=1) instead of 1st iteration (i=0), otherwise doesn't work since h initialized to zeroes 
                    model.verify_gradients(x, y_pred, err, loss)
                    break
                model.update_weights(x, y_pred, err, lr)
                
                # Update hidden state
                model.h_prev = model.h.clone().detach()

                # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
                if loss_state is None or torch.all(x.squeeze() == torch.tensor(loss_state)).item():
                    # Accumulate loss across epoch
                    epoch_loss += loss.item()

                # Update progress bar
                if show_progress:
                    pbar.set_postfix({'epoch': epoch, 'loss': f"{epoch_loss:.4f}"})
                    pbar.update(1)
            
            # Collect losses
            epoch_losses.append(epoch_loss)  # Store the loss value

        # Check if the current epoch loss is the minimum
        if epoch_loss < min_loss:
            min_loss = epoch_loss
            if save_model:
                torch.save(model.state_dict(), save_path)
            # print(f"Epoch {epoch}: New minimum loss {min_loss:.4f}. Model saved to {save_path}.")
    
    # Load the best model at the end
    if save_model:
        model.load_state_dict(torch.load(save_path))
        print(f"Model loaded from {save_path} with minimum loss {min_loss:.4f}.")
    
    return epoch_losses, min_loss


def test_RNN(dataloader, model, loss_state=None, print_predictions=True, return_loss=True, ts_good_probs=None):
    
    # Initialise lists to store predictions & hidden states and accumulate losses
    y_preds, RNN_state, gate_state = [], [], [] 
    loss_mse, loss_ce = 0.0, 0.0
    loss_fn_mse, loss_fn_ce = nn.MSELoss(), nn.CrossEntropyLoss()

    model.eval()
    model.init_hidden()

    for i, (x, y_true) in enumerate(dataloader):
        with torch.no_grad():

            # Adjust shape for PyTorch RNNs (when using tBPTT1)
            if isinstance(model, RNN) and (model.n_back == 1):
                x = x.unsqueeze(1)  # Add sequence dimension

            # Forward pass and update hidden state
            if getattr(model, "dual_input", False):
                if i == 0:
                    x2 = torch.zeros_like(y_true)  # Initialize second input to zeros for first iteration
                x = torch.cat([x, x2], dim=-1)
                x2 = y_true.clone().detach()  # Use previous output as second input for next iteration
            y_pred, hidden = model(x)
            model.h_prev = model.h.clone().detach()

            # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
            if loss_state is None or torch.all(x.squeeze() == torch.tensor(loss_state)).item():  
                # Accumulate loss
                loss_mse += loss_fn_mse(y_pred, y_true).item()
                # ce_logits, ce_target = _ce_inputs_from_output(y_pred, y_true)
                # loss_ce += loss_fn_ce(ce_logits, ce_target).item()
                
                # Print example predictions
                if print_predictions:
                    if ts_good_probs is not None:
                        if i % 3 == 2:
                            print("A prob:", ts_good_probs[i])
                            print("State:", x[0][-1])
                            print("True:", y_true[0], "Predicted:", y_pred[0])
                            print()
                    else:
                        if i > len(dataloader) - 100: # and torch.all(x[0] == torch.tensor([0., 0., 0., 1.])).item():
                            print("Input:", x[0])
                            print("Target:", y_true[0], "Prediction:", y_pred[0], "\n")

                # Append predictions and hidden state
                y_preds.append(y_pred[0])     
                RNN_state.append(hidden[0])
        
    # Print final losses
    print(f"Test MSE Loss: {loss_mse / len(dataloader):.3g}")
    # print(f"Test CE Loss: {loss_ce / len(dataloader):.3g}")

    # Convert to numpy arrays
    y_preds = np.array([tensor.detach().numpy() for tensor in y_preds])
    rnn_state = np.array([tensor.detach().numpy() for tensor in RNN_state])
    if return_loss:
        return y_preds, rnn_state, loss_mse
    else:
        return y_preds, rnn_state


def train_tPC(dataloader, model, loss_fn, optimizer, inf_iters, inf_lr, n_layers=1, epochs=1, loss_state=None, save_model=True, save_path=None, show_progress=True):

    if save_path is None:
        save_path = os.path.join("..", "intermediate", "model_temp.pth")

    epoch_losses, energy_losses, hidden_losses, obs_losses,  = [], [], [], []
    min_loss = float('inf')  # Initialise minimum loss to infinity

    for epoch in range(epochs):
        epoch_loss, energy_loss, hidden_loss, obs_loss = 0, 0, 0, 0
        model.train()
        model.init_hidden()

        with tqdm(total=len(dataloader.dataset)) if show_progress else nullcontext() as pbar:
            for i, (u, x) in enumerate(dataloader):

                if getattr(model, "dual_input", False):
                    if i == 0:
                        u2 = torch.zeros_like(x)  # Initialize second input to zeros for first iteration
                    u = torch.cat([u, u2], dim=-1)
                    u2 = x.clone().detach()  # Use previous output as second input for next iteration

                # Forward pass to calculate loss
                with torch.no_grad():
                    if n_layers == 1:
                        _, pred_x = model(u)
                    elif n_layers == 2:
                        _, _, pred_x = model(u)
                    elif n_layers == 3:
                        _, _, _, pred_x = model(u)
                    else:
                        raise ValueError("Only supports 1, 2 or 3 layers.")
                    loss = loss_fn(pred_x, x)          

                # Inference
                model.inference(inf_iters, inf_lr, x, u)
                energy = model.update_grads(x, u)

                # Backward and optimize
                optimizer.zero_grad()
                energy.backward()
                optimizer.step()

                # Update the hidden state
                model.prev_z = model.z.clone().detach()
                if n_layers == 2 or n_layers == 3:
                    model.prev_s = model.s.clone().detach()
                if n_layers == 3:
                    model.prev_q = model.q.clone().detach()
                if model.reset_hidden:
                    model.init_hidden()  # Reset hidden state at each time step

                # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
                if loss_state is None or torch.all(u.squeeze() == torch.tensor(loss_state)).item():
                    # Accumulate loss across epoch
                    epoch_loss += loss.item()
                    energy_loss += energy.item()
                    hidden_loss += model.hidden_loss.item()
                    obs_loss += model.obs_loss.item()

                # Update progress bar
                if show_progress:
                    pbar.set_postfix({'epoch': epoch, 'loss': f"{epoch_loss:.4f}"})
                    pbar.update(1)

            # Collect losses
            epoch_losses.append(epoch_loss)
            energy_losses.append(energy_loss)
            hidden_losses.append(hidden_loss)
            obs_losses.append(obs_loss)

            # Check if the current epoch loss is the minimum
            if epoch_loss < min_loss:
                min_loss = epoch_loss
                if save_model:
                    torch.save(model.state_dict(), save_path)
                # print(f"Epoch {epoch}: New minimum loss {min_loss:.4f}. Model saved to {save_path}.")
    
    # Load the best model at the end
    if save_model:
        model.load_state_dict(torch.load(save_path))
        print(f"Model loaded from {save_path} with minimum loss {min_loss:.4f}.")

    return epoch_losses, energy_losses, hidden_losses, obs_losses, min_loss


def train_tPC_eprop(dataloader, model, loss_fn, learn_lr, inf_iters, inf_lr, epochs=1, loss_state=None, verify=False, save_model=True, save_path=None, show_progress=True):

    if save_path is None:
        save_path = os.path.join("..", "intermediate", "model_temp.pth")

    epoch_losses, energy_losses, hidden_losses, obs_losses,  = [], [], [], []
    min_loss = float('inf')  # Initialise minimum loss to infinity

    for epoch in range(epochs):
        epoch_loss, energy_loss, hidden_loss, obs_loss = 0, 0, 0, 0
        model.train()
        model.init_hidden()

        with tqdm(total=len(dataloader.dataset)) if show_progress else nullcontext() as pbar:
            for i, (u, x) in enumerate(dataloader):

                # Forward pass to calculate loss
                with torch.no_grad():                    
                    _, pred_x = model(u)
                    loss = loss_fn(pred_x, x)  

                # Run inference and compute gradients with torch.no_grad() unless verifying gradients
                with torch.no_grad() if not verify else nullcontext():
                    model.inference(inf_iters, inf_lr, x, u)
                    err_z, err_x, energy = model.update_grads(x, u)

                # Update weights (optionally check whether gradients correct)
                if verify and epoch == 0 and i == 1:        # Run on 2nd iteration (i=1) instead of 1st iteration (i=0), otherwise doesn't work since h initialized to zeroes 
                    model.verify_gradients(err_z, err_x, energy, u)
                    break
                model.update_weights(err_z, err_x, learn_lr, u)

                # Update the hidden state
                model.prev_z = model.z.clone().detach()

                # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
                if loss_state is None or torch.all(u.squeeze() == torch.tensor(loss_state)).item():
                    # Accumulate loss across epoch
                    epoch_loss += loss.item()
                    energy_loss += energy.item()
                    hidden_loss += model.hidden_loss.item()
                    obs_loss += model.obs_loss.item()

                # Update progress bar
                if show_progress:
                    pbar.set_postfix({'epoch': epoch, 'loss': f"{epoch_loss:.4f}"})
                    pbar.update(1)

            # Collect losses
            epoch_losses.append(epoch_loss)
            energy_losses.append(energy_loss)
            hidden_losses.append(hidden_loss)
            obs_losses.append(obs_loss)

            # Check if the current epoch loss is the minimum
            if epoch_loss < min_loss:
                min_loss = epoch_loss
                if save_model:
                    torch.save(model.state_dict(), save_path)
                # print(f"Epoch {epoch}: New minimum loss {min_loss:.4f}. Model saved to {save_path}.")
    
    # Load the best model at the end
    if save_model:
        model.load_state_dict(torch.load(save_path))
        print(f"Model loaded from {save_path} with minimum loss {min_loss:.4f}.")

    return epoch_losses, energy_losses, hidden_losses, obs_losses, min_loss


def test_tPC(dataloader, model, inf_iters, inf_lr, n_layers=1, loss_state=None, print_predictions=True, return_loss=True, return_z=True, ts_good_probs=None):
    
    # Initialise lists to store predictions & hidden states and accumulate losses
    y_preds, tpc_state = [], []
    loss_mse, loss_ce = 0.0, 0.0
    loss_fn_mse, = nn.MSELoss()

    model.eval()
    model.init_hidden()

    for i, (u, x) in enumerate(dataloader):
        with torch.no_grad():
        
            if getattr(model, "dual_input", False):
                if i == 0:
                    u2 = torch.zeros_like(x)  # Initialize second input to zeros for first iteration
                u = torch.cat([u, u2], dim=-1)
                u2 = x.clone().detach()  # Use previous output as second input for next iteration

            # Forward pass and update hidden state
            if n_layers == 1:
                pred_z, pred_x = model(u)
            elif n_layers == 2:
                pred_s, pred_z, pred_x = model(u)
            elif n_layers == 3:                
                pred_q, pred_s, pred_z, pred_x = model(u)
            else:
                raise ValueError("Only supports 1, 2 or 3 layers.")

            # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
            if loss_state is None:
                # print(u) Check state when matches loss_state
                # Accumulate loss
                loss_mse += loss_fn_mse(pred_x, x).item()

            model.inference(inf_iters, inf_lr, x, u)
            model.prev_z = model.z.clone().detach()
            if n_layers == 2 or n_layers == 3:
                model.prev_s = model.s.clone().detach()
            if n_layers == 3:
                model.prev_q = model.q.clone().detach()

            # If loss_state specified, only accumulate loss for inputs matching this state, otherwise accumulate for all inputs
            if True: # loss_state is None or matches_loss_state:

                # Print example predictions
                if print_predictions:
                    if ts_good_probs is not None:
                        if i % 3 == 2:
                            print("A prob:", ts_good_probs[i])
                            print("State:", u[0])
                            print("True:", x[0], "Predicted:", pred_x[0])
                            print()
                    else:
                        if i > len(dataloader) - 100: # and torch.all(x[0] == torch.tensor([0., 0., 0., 1.])).item():
                            print("Input:", u[0])
                            print("Target:", x[0], "Prediction:", pred_x[0], "\n")

                # Append predictions and hidden state
                y_preds.append(pred_x[0])
                if return_z:     
                    tpc_state.append(pred_z[0])
                else:
                    tpc_state.append(pred_s[0])
                # tpc_state.append(model.z[0])
    
    # Print final losses
    print(f"Test MSE Loss: {loss_mse / len(dataloader):.3g}")
    print(f"Test CE Loss: {loss_ce / len(dataloader):.3g}")

    # Convert to numpy arrays
    y_preds = np.array([tensor.detach().numpy() for tensor in y_preds])
    tpc_state = np.array([tensor.detach().numpy() for tensor in tpc_state])
    if return_loss:
        return y_preds, tpc_state, loss_mse
        # return y_preds, tpc_state, (loss_mse, loss_ce)    # To check both losses
    else:
        return y_preds, tpc_state
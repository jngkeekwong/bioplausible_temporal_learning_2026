import torch
import torch.nn as nn
from src.utils import *


class RFLO(nn.Module):
    """
    Random Feedback Local Online (RFLO) learning.
    To add description later.
    """
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='linear', bias=True, random_feedback=False, alpha=0.9, seed=None):
        super(RFLO, self).__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.alpha = alpha 
        self.bias = bias
        self.random_feedback = random_feedback

        # Initialise weights
        self.Win = nn.Linear(input_size, hidden_size, bias=bias)
        self.Wr = nn.Linear(hidden_size, hidden_size, bias=False)
        self.Wout = nn.Linear(hidden_size, output_size, bias=bias)
        self.Wfb = nn.Linear(output_size, hidden_size, bias=bias) 

        # Initialise eligibility traces
        self.E_Win = torch.zeros_like(self.Win.weight)
        self.E_Wr = torch.zeros_like(self.Wr.weight)
        self.E_bin = torch.zeros_like(self.Win.bias) if bias else None

        # Initialise dynamic variables
        self.u = torch.zeros((batch_size, hidden_size))
        self.c = torch.zeros((batch_size, hidden_size))
        self.h = torch.zeros((batch_size, hidden_size))
        self.h_prev = torch.zeros((batch_size, hidden_size))
        
        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        elif nonlin == 'relu':
            self.nonlin = ReLU()
        else:
            raise ValueError("no such nonlinearity!")

    def init_hidden(self):

        self.h = torch.zeros((self.batch_size, self.hidden_size))
        self.h_prev = torch.zeros((self.batch_size, self.hidden_size))

    def reset_traces(self):
        
        self.E_Win.zero_()
        self.E_Wr.zero_()
        if self.E_bin is not None:
            self.E_bin.zero_()

    def forward(self, x):
        
        self.u = self.Win(x) + self.Wr(self.h_prev)                     # Compute pre-activation
        self.c = self.nonlin(self.u)                                    # Compute candidate hidden state
        self.h = (1 - self.alpha) * self.h_prev + self.alpha * self.c   # Compute new hidden state
        y = self.Wout(self.h)                                           # Compute output          

        return y, self.h

    def update_weights(self, x, y, err, lr):

        with torch.no_grad():
            # Compute eligibility traces
            self.E_Win = (1 - self.alpha) * self.E_Win + self.alpha * (self.nonlin.deriv(self.u).T @ x)
            self.E_Wr = (1 - self.alpha) * self.E_Wr + self.alpha * (self.nonlin.deriv(self.u).T @ self.h_prev) 
            self.E_bin = (1 - self.alpha) * self.E_bin + self.alpha * (self.nonlin.deriv(self.u).T).squeeze() if self.E_bin is not None else None
            
            # Compute derivatives 
            if self.random_feedback:
                delta_Win = (err @ self.Wfb.weight.T).T * self.E_Win * 1/y.numel()
                delta_Wr = (err @ self.Wfb.weight.T).T * self.E_Wr * 1/y.numel()
                delta_Wout = err.T @ self.h * 1/y.numel()
                if self.bias:
                    delta_bin = (err @ self.Wfb.weight.T).T.squeeze() * self.E_bin * 1/y.numel()
                    delta_bout = err.T.squeeze() * 1/y.numel()

            else:
                delta_Win = (err @ self.Wout.weight).T * self.E_Win * 1/y.numel()
                delta_Wr = (err @ self.Wout.weight).T * self.E_Wr * 1/y.numel()
                delta_Wout = err.T @ self.h * 1/y.numel()
                if self.bias:
                    delta_bin = (err @ self.Wout.weight).T.squeeze() * self.E_bin * 1/y.numel()
                    delta_bout = err.T.squeeze() * 1/y.numel()

            # Update weights
            self.Win.weight.data -= lr * delta_Win
            self.Wr.weight.data -= lr * delta_Wr
            self.Wout.weight.data -= lr * delta_Wout
            if self.bias:
                self.Win.bias.data -= lr * delta_bin
                self.Wout.bias.data -= lr * delta_bout

    def verify_gradients(self, x, y, err, loss):

        # Compute derivatives manually (without eligibility traces)
        delta_Win = (err @ self.Wout.weight).T * self.alpha * (self.nonlin.deriv(self.u).T @ x) * 1/y.numel()
        delta_Wr = (err @ self.Wout.weight).T * self.alpha * (self.nonlin.deriv(self.u).T @ self.h_prev) * 1/y.numel()
        delta_Wout = err.T @ self.h * 1/y.numel()
        if self.bias:
            delta_bin = (err @ self.Wout.weight).T.squeeze() * self.alpha * (self.nonlin.deriv(self.u).T).squeeze() * 1/y.numel()
            delta_bout = err.T.squeeze() * 1/y.numel()

        # Compute derivatives using autograd
        dL_dWin = torch.autograd.grad(loss, self.Win.weight, retain_graph=True)[0]
        dL_dWr = torch.autograd.grad(loss, self.Wr.weight, retain_graph=True)[0]
        dL_dWout = torch.autograd.grad(loss, self.Wout.weight, retain_graph=True)[0]
        if self.bias:
            dL_dbin = torch.autograd.grad(loss, self.Win.bias, retain_graph=True)[0]
            dL_dbout = torch.autograd.grad(loss, self.Wout.bias, retain_graph=True)[0]

        # Check whether equal
        assert torch.allclose(delta_Win, dL_dWin), "Win weight update does not match autograd!"
        assert torch.allclose(delta_Wr, dL_dWr), "Wr weight update does not match autograd!"
        assert torch.allclose(delta_Wout, dL_dWout), "Wout weight update does not match autograd!"
        if self.bias:
            assert torch.allclose(delta_bin, dL_dbin), "Win bias update does not match autograd!"
            assert torch.allclose(delta_bout, dL_dbout), "Wout bias update does not match autograd!"


class TemporalPCE(nn.Module):
    """
    Temporal predictive coding with eligibility traces.
    """
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='tanh', bias=True, use_input=True, alpha=0.5, seed=None):
        super(TemporalPCE, self).__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.alpha = alpha 
        self.bias = bias
        self.use_input = use_input
        self.n_layers = 1

        # Initialise weights
        self.Win = nn.Linear(input_size, hidden_size, bias=bias)
        self.Wr = nn.Linear(hidden_size, hidden_size, bias=False)
        self.Wout = nn.Linear(hidden_size, output_size, bias=bias)

        # Initialise eligibility traces
        self.E_Win = torch.zeros_like(self.Win.weight)
        self.E_Wr = torch.zeros_like(self.Wr.weight)
        self.E_bin = torch.zeros_like(self.Win.bias) if bias else None

        # Initialise dynamic variables
        self.v = torch.zeros((batch_size, hidden_size))
        self.c = torch.zeros((batch_size, hidden_size))
        self.z = torch.zeros((batch_size, hidden_size))
        self.prev_z = torch.zeros((batch_size, hidden_size))
        
        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        else:
            raise ValueError("no such nonlinearity!")
  
    def init_hidden(self):

        self.v = torch.zeros((self.batch_size, self.hidden_size))
        self.c = torch.zeros((self.batch_size, self.hidden_size))
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))

    def reset_traces(self):
        
        self.E_Win.zero_()
        self.E_Wr.zero_()
        if self.E_bin is not None:
            self.E_bin.zero_()

    def forward(self, u=None, update_self=True):

        if self.use_input:
            pred_v = self.Wr(self.prev_z) + self.Win(u)
        else:
            pred_v = self.Wr(self.prev_z)

        # Interpolate between the previous hidden state and the predicted hidden state
        pred_z = (1 - self.alpha) * self.prev_z + self.alpha * pred_v

        # Predict output from the predicted hidden state
        pred_c = self.nonlin(pred_z)
        pred_x = self.Wout(pred_c)

        # Cache the predicted state, but keep the return signature unchanged
        if update_self:
            self.v = pred_v
            self.c = pred_c

        return pred_z, pred_x

    def update_errs(self, x, u=None):
        
        pred_z, _ = self.forward(u, update_self=False) 
        pred_c = self.nonlin(self.z)
        pred_x = self.Wout(pred_c)
        err_z = self.z - pred_z
        err_x = x - pred_x

        return err_z, err_x

    def update_nodes(self, x, u=None, inf_lr=0.05, update_x=False):

        err_z, err_x = self.update_errs(x, u)
        delta_z = err_z - self.nonlin.deriv(self.z) * torch.matmul(err_x, self.Wout.weight.detach().clone())
        self.z -= inf_lr * delta_z
        if update_x:
            delta_x = err_x
            x -= inf_lr * delta_x

    def inference(self, inf_iters, inf_lr, x, u=None, update_x=False):
        """prev_z should be set up outside the inference, from the previous timestep
        After every time step, we change prev_z to self.z
        """
        with torch.no_grad():
            # initialise the current hidden state with a forward pass
            self.z, _ = self.forward(u)

            # update the values nodes
            for i in range(inf_iters):
                self.update_nodes(x, u, inf_lr, update_x)

    def update_grads(self, x, u=None):
        """x: input at a particular timestep in stimulus
        Could add some sparse penalty to weights
        """
        err_z, err_x = self.update_errs(x, u)
        self.hidden_loss = 0.5 * torch.sum(err_z ** 2)
        self.obs_loss = 0.5 * torch.sum(err_x ** 2)
        energy = self.hidden_loss + self.obs_loss
        
        return err_z, err_x, energy

    def update_weights(self, err_z, err_x, lr, u=None):

        with torch.no_grad():
            # Compute eligibility traces
            self.E_Win = (1 - self.alpha) * self.E_Win + self.alpha * u
            self.E_Wr = (1 - self.alpha) * self.E_Wr + self.alpha * self.prev_z
            self.E_bin = (1 - self.alpha) * self.E_bin + self.alpha if self.E_bin is not None else None 

            # Compute derivatives 
            delta_Win = -err_z.T * self.E_Win
            delta_Wr = -err_z.T * self.E_Wr
            delta_Wout = -err_x.T @ self.nonlin(self.z)
            if self.bias:
                delta_bin = -err_z.T.squeeze() * self.E_bin
                delta_bout = -err_x.T.squeeze()

            # Update weights
            self.Win.weight.data -= lr * delta_Win
            self.Wr.weight.data -= lr * delta_Wr
            self.Wout.weight.data -= lr * delta_Wout
            if self.bias:
                self.Win.bias.data -= lr * delta_bin
                self.Wout.bias.data -= lr * delta_bout

    def verify_gradients(self, err_z, err_x, loss, u=None):

        # Compute derivatives manually (without eligibility traces)
        delta_Win = -err_z.T * self.alpha * u
        delta_Wr = -err_z.T * self.alpha * self.prev_z 
        delta_Wout = -err_x.T @ self.nonlin(self.z)
        if self.bias:
            delta_bin = -err_z.T.squeeze() * self.alpha
            delta_bout = -err_x.T.squeeze()

        # Compute derivatives using autograd
        dL_dWin = torch.autograd.grad(loss, self.Win.weight, retain_graph=True)[0]
        dL_dWr = torch.autograd.grad(loss, self.Wr.weight, retain_graph=True)[0]
        dL_dWout = torch.autograd.grad(loss, self.Wout.weight, retain_graph=True)[0]
        if self.bias:
            dL_dbin = torch.autograd.grad(loss, self.Win.bias, retain_graph=True)[0]
            dL_dbout = torch.autograd.grad(loss, self.Wout.bias, retain_graph=True)[0]

        # Check whether equal to autograd
        assert torch.allclose(delta_Win, dL_dWin), "Win weight update does not match autograd!"
        assert torch.allclose(delta_Wr, dL_dWr), "Wr weight update does not match autograd!"
        assert torch.allclose(delta_Wout, dL_dWout), "Wout weight update does not match autograd!"
        if self.bias:
            assert torch.allclose(delta_bin, dL_dbin), "Win bias update does not match autograd!"
            assert torch.allclose(delta_bout, dL_dbout), "Wout bias update does not match autograd!"


class TemporalPC1(nn.Module):
    """
    Temporal predictive coding with eligibility traces.
    As a control for TemporalPCE (with alpha = 1.0), equivalent formulation to RNN/e-prop
    """
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='tanh', bias=True, use_input=True, alpha=1.0, seed=None):
        super(TemporalPC1, self).__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.alpha = alpha 
        self.bias = bias
        self.use_input = use_input
        self.n_layers = 1

        # Initialise weights
        self.Win = nn.Linear(input_size, hidden_size, bias=bias)
        self.Wr = nn.Linear(hidden_size, hidden_size, bias=False)
        self.Wout = nn.Linear(hidden_size, output_size, bias=bias)

        # Initialise eligibility traces
        self.E_Win = torch.zeros_like(self.Win.weight)
        self.E_Wr = torch.zeros_like(self.Wr.weight)
        self.E_bin = torch.zeros_like(self.Win.bias) if bias else None

        # Initialise dynamic variables
        self.v = torch.zeros((batch_size, hidden_size))
        self.c = torch.zeros((batch_size, hidden_size))
        self.z = torch.zeros((batch_size, hidden_size))
        self.prev_z = torch.zeros((batch_size, hidden_size))
        
        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        else:
            raise ValueError("no such nonlinearity!")
  
    def init_hidden(self):

        self.v = torch.zeros((self.batch_size, self.hidden_size))
        self.c = torch.zeros((self.batch_size, self.hidden_size))
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))

    def reset_traces(self):
        
        self.E_Win.zero_()
        self.E_Wr.zero_()
        if self.E_bin is not None:
            self.E_bin.zero_()

    def forward(self, u=None, update_self=True):

        if self.use_input:
            pred_v = self.Wr(self.prev_z) + self.Win(u)
        else:
            pred_v = self.Wr(self.prev_z)
        pred_c = self.nonlin(pred_v)

        # Interpolate between the previous hidden state and the predicted hidden state
        pred_z = (1 - self.alpha) * self.prev_z + self.alpha * pred_c
        pred_x = self.Wout(pred_z)

        # Cache the predicted state, but keep the return signature unchanged
        if update_self:
            self.v = pred_v
            self.c = pred_c

        return pred_z, pred_x

    def update_errs(self, x, u=None):
        
        pred_z, _ = self.forward(u, update_self=False) 
        pred_x = self.Wout(self.z)
        err_z = self.z - pred_z
        err_x = x - pred_x

        return err_z, err_x

    def update_nodes(self, x, u=None, inf_lr=0.05, update_x=False):

        err_z, err_x = self.update_errs(x, u)
        delta_z = err_z - torch.matmul(err_x, self.Wout.weight.detach().clone())
        self.z -= inf_lr * delta_z
        if update_x:
            delta_x = err_x
            x -= inf_lr * delta_x

    def inference(self, inf_iters, inf_lr, x, u=None, update_x=False):
        """prev_z should be set up outside the inference, from the previous timestep
        After every time step, we change prev_z to self.z
        """
        with torch.no_grad():
            # initialise the current hidden state with a forward pass
            self.z, _ = self.forward(u)

            # update the values nodes
            for i in range(inf_iters):
                self.update_nodes(x, u, inf_lr, update_x)

    def update_grads(self, x, u=None):
        """x: input at a particular timestep in stimulus
        Could add some sparse penalty to weights
        """
        err_z, err_x = self.update_errs(x, u)
        self.hidden_loss = 0.5 * torch.sum(err_z ** 2)
        self.obs_loss = 0.5 * torch.sum(err_x ** 2)
        energy = self.hidden_loss + self.obs_loss
        
        return err_z, err_x, energy

    def update_weights(self, err_z, err_x, lr, u=None):

        with torch.no_grad():
            # Compute eligibility traces
            self.E_Win = (1 - self.alpha) * self.E_Win + self.alpha * (self.nonlin.deriv(self.v).T @ u) 
            self.E_Wr = (1 - self.alpha) * self.E_Wr + self.alpha * (self.nonlin.deriv(self.v).T @ self.prev_z) 
            self.E_bin = (1 - self.alpha) * self.E_bin + self.alpha * (self.nonlin.deriv(self.v).T).squeeze() if self.E_bin is not None else None  

            # Compute derivatives 
            delta_Win = -err_z.T * self.E_Win
            delta_Wr = -err_z.T * self.E_Wr
            delta_Wout = -err_x.T @ self.z
            if self.bias:
                delta_bin = -err_z.T.squeeze() * self.E_bin
                delta_bout = -err_x.T.squeeze()

            # Update weights
            self.Win.weight.data -= lr * delta_Win
            self.Wr.weight.data -= lr * delta_Wr
            self.Wout.weight.data -= lr * delta_Wout
            if self.bias:
                self.Win.bias.data -= lr * delta_bin
                self.Wout.bias.data -= lr * delta_bout

    def verify_gradients(self, err_z, err_x, loss, u=None):

        # Compute derivatives manually (without eligibility traces)
        delta_Win = -err_z.T * self.alpha * (self.nonlin.deriv(self.v).T @ u) 
        delta_Wr = -err_z.T * self.alpha * (self.nonlin.deriv(self.v).T @ self.prev_z) 
        delta_Wout = -err_x.T @ self.z
        if self.bias:
            delta_bin = -err_z.T.squeeze() * self.alpha * (self.nonlin.deriv(self.v).T).squeeze()
            delta_bout = -err_x.T.squeeze()

        # Compute derivatives using autograd
        dL_dWin = torch.autograd.grad(loss, self.Win.weight, retain_graph=True)[0]
        dL_dWr = torch.autograd.grad(loss, self.Wr.weight, retain_graph=True)[0]
        dL_dWout = torch.autograd.grad(loss, self.Wout.weight, retain_graph=True)[0]
        if self.bias:
            dL_dbin = torch.autograd.grad(loss, self.Win.bias, retain_graph=True)[0]
            dL_dbout = torch.autograd.grad(loss, self.Wout.bias, retain_graph=True)[0]

        # Check whether equal to autograd
        assert torch.allclose(delta_Win, dL_dWin), "Win weight update does not match autograd!"
        assert torch.allclose(delta_Wr, dL_dWr), "Wr weight update does not match autograd!"
        assert torch.allclose(delta_Wout, dL_dWout), "Wout weight update does not match autograd!"
        if self.bias:
            assert torch.allclose(delta_bin, dL_dbin), "Win bias update does not match autograd!"
            assert torch.allclose(delta_bout, dL_dbout), "Wout bias update does not match autograd!"
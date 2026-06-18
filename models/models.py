import torch
import torch.nn as nn
from src.utils import *
   

class RNN(nn.Module):
    """RNN or GRU using PyTorch's built-in modules"""
    def __init__(self, input_size, hidden_size, output_size, n_layers=1, n_back=1, batch_size=1, nonlinearity='tanh', bias=True, use_GRU=True, seed=None):
        super(RNN, self).__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.n_back = n_back
        self.batch_size = batch_size
        self.reset_hidden = False

        # Initialise weights
        if use_GRU:
            self.rnn = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=self.n_layers, bias=bias, batch_first=True)
        else:
            self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, num_layers=self.n_layers, nonlinearity=nonlinearity, bias=bias, batch_first=True)
        self.Wout = nn.Linear(hidden_size, output_size, bias=bias)
        init_kaiming_uniform(self.rnn)

        # Initialise dynamic variables
        self.h = torch.zeros((self.n_layers, self.batch_size, self.hidden_size))
        self.h_prev = torch.zeros((self.n_layers, self.batch_size, self.hidden_size))  

    def init_hidden(self):

        self.h = torch.zeros((self.n_layers, self.batch_size, self.hidden_size))
        self.h_prev = torch.zeros((self.n_layers, self.batch_size, self.hidden_size))  

    def forward(self, x, layer_idx=-1):
        
        # If using tBPTT with n_back >= 10, reset self.h_prev before each forward pass
        if self.n_back >= 10:
            self.h_prev = torch.zeros_like(self.h_prev)

        _, self.h = self.rnn(x, self.h_prev)
        hidden = self.h[layer_idx, :, :]        # For multi-layer RNN, can extract hidden state from specific layer   
        y = self.Wout(hidden)

        return y, hidden


class SimpleRNN(nn.Module):
    """Simple RNN implementation, using own code"""
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='tanh', bias=True, use_input=True, dual_input=False, init_Wr=None, mode=None, reset_hidden=False, seed=None):
        super(SimpleRNN, self).__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.use_input = use_input
        self.dual_input = dual_input
        self.init_Wr = init_Wr
        self.mode = mode
        self.reset_hidden = reset_hidden

        # Initialise weights
        self.Win = nn.Linear(input_size, hidden_size, bias=bias)
        self.Wr = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.Wout = nn.Linear(hidden_size, output_size, bias=bias)

        # Initialise dynamic variables
        self.h = torch.zeros((self.batch_size, self.hidden_size))
        self.h_prev = torch.zeros((self.batch_size, self.hidden_size))  

        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        else:
            raise ValueError("no such nonlinearity!")
        
        if init_Wr == 'orthogonal':
            nn.init.orthogonal_(self.Wr.weight)

        if mode == 'reservoir':
        # Freeze all weights except output weights                                                      
            for name, param in self.named_parameters():
                if name not in ['Wout.weight', 'Wout.bias']:
                    param.requires_grad = False  

    def init_hidden(self):

        self.h = torch.zeros((self.batch_size, self.hidden_size))
        self.h_prev = torch.zeros((self.batch_size, self.hidden_size))  

    def forward(self, x):
        
        if self.use_input:
            self.h = self.nonlin(self.Wr(self.h_prev) + self.Win(x))
        else:
            self.h = self.nonlin(self.Wr(self.h_prev))
        y = self.Wout(self.h)

        return y, self.h
   

class TemporalPC(nn.Module):
    """Multi-layer tPC class, using autograd"""
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='linear', bias=True, use_input=True, dual_input=False, init_Wr=None, mode=None, reset_hidden=False, seed=None):
        super(TemporalPC, self).__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.use_input = use_input
        self.dual_input = dual_input
        self.n_layers = 1
        self.init_Wr = init_Wr
        self.mode = mode
        self.reset_hidden = reset_hidden
        
        # Initialise weights
        self.Win = nn.Linear(input_size, hidden_size, bias=bias)
        self.Wr = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.Wout = nn.Linear(hidden_size, output_size, bias=bias)
        
        # Initialise dynamic variables and losses
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))  
        self.hidden_loss = None
        self.obs_loss = None

        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        else:
            raise ValueError("no such nonlinearity!")  

        if init_Wr == 'orthogonal':
            nn.init.orthogonal_(self.Wr.weight)

        if mode == 'reservoir':
        # Freeze all weights except output weights                                                      
            for name, param in self.named_parameters():
                if name not in ['Wout.weight', 'Wout.bias']:
                    param.requires_grad = False  

    def init_hidden(self):
        
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))  

    def forward(self, u=None):

        if self.use_input:
            pred_z = self.nonlin(self.Wr(self.prev_z) + self.Win(u))
        else:
            pred_z = self.nonlin(self.Wr(self.prev_z))
        pred_x = self.Wout(pred_z) 
        
        return pred_z, pred_x

    def update_errs(self, x, u=None):

        pred_z, _ = self.forward(u) 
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
        self.hidden_loss = torch.sum(err_z ** 2)
        self.obs_loss = torch.sum(err_x ** 2)
        energy = self.hidden_loss + self.obs_loss
        
        return energy


class TemporalPCL2(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='tanh', bias=True, use_input=True, input_at_top=True, freeze_weights=None, seed=None):
        """Multi-layer tPC class, using autograd
        2-layer tPC network, with recurrence in both layers
        """
        super(TemporalPCL2, self).__init__()
        if seed is not None:
            torch.manual_seed(seed) 
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.use_input = use_input
        self.input_at_top = input_at_top
        self.n_layers = 2
        self.reset_hidden = False
        self.freeze_weights = freeze_weights

        # Initialise weights
        if self.use_input:
            if self.input_at_top:
                self.Win_s = nn.Linear(input_size, hidden_size, bias=bias)
                self.Wr_s = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Wout_s = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Win_z = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Wr_z = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Wout_z = nn.Linear(hidden_size, output_size, bias=bias)
            else:
                self.Win_s = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Wr_s = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Wout_s = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Win_z = nn.Linear(input_size, hidden_size, bias=bias)
                self.Wr_z = nn.Linear(hidden_size, hidden_size, bias=bias)
                self.Wout_z = nn.Linear(hidden_size, output_size, bias=bias)
        else:
            self.Win_s = nn.Linear(input_size, hidden_size, bias=bias)
            self.Wr_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            # self.Win_z = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wr_z = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_z = nn.Linear(hidden_size, output_size, bias=bias)

        # Initialise dynamic variables and losses
        self.v_s = torch.zeros((self.batch_size, self.hidden_size))
        self.s = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_s = torch.zeros((self.batch_size, self.hidden_size))
        self.v_z = torch.zeros((self.batch_size, self.hidden_size))  
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))  
        self.hidden_loss = None
        self.obs_loss = None

        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        else:
            raise ValueError("no such nonlinearity!")      

        # Freeze weights in top layer
        if freeze_weights == 'top':                                                      
            for name, param in self.named_parameters():
                if name not in ['Win_z.weight', 'Wr_z.weight', 'Wout_z.weight', 
                                'Win_z.bias', 'Wr_z.bias', 'Wout_z.bias']:
                    param.requires_grad = False  

        # Freeze weights in bottom layer                                                      
        elif freeze_weights == 'bottom':
            for name, param in self.named_parameters():
                if name not in ['Win_s.weight', 'Wr_s.weight', 'Wout_s.weight', 
                                'Win_s.bias', 'Wr_s.bias', 'Wout_s.bias']:
                    param.requires_grad = False  

    def init_hidden(self):
        
        self.v_s = torch.zeros((self.batch_size, self.hidden_size))
        self.s = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_s = torch.zeros((self.batch_size, self.hidden_size))  
        self.v_z = torch.zeros((self.batch_size, self.hidden_size))
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))  

    def forward(self, u=None, update_self=True):
        
        if self.use_input:
            if self.input_at_top:
                pred_vs = self.Wr_s(self.prev_s) + self.Win_s(u) 
                pred_s = self.nonlin(pred_vs)
                pred_vz = self.Wr_z(self.prev_z) + self.Wout_s(pred_s) + self.Win_z(self.prev_s)
                pred_z = self.nonlin(pred_vz)
            else:
                pred_vs = self.Wr_s(self.prev_s) + self.Win_s(self.prev_z)
                pred_s = self.nonlin(pred_vs)
                pred_vz = self.Wr_z(self.prev_z) + self.Wout_s(pred_s) + self.Win_z(u)
                pred_z = self.nonlin(pred_vz)
        else:
            # pred_s = self.nonlin(self.Wr_s(self.prev_s))
            # pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(pred_s))
            pred_s = self.nonlin(self.Wr_s(self.prev_s) + self.Win_s(u))        # Temp: Allow input at top
            pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(pred_s))  # but remove delayed input

        pred_x = self.Wout_z(pred_z) 

        # Cache the predicted state, but keep the return signature unchanged
        if update_self:
            self.v_s = pred_vs
            self.v_z = pred_vz

        return pred_s, pred_z, pred_x

    def update_errs(self, x, u=None):

        pred_s, _, _ = self.forward(u, update_self=False)

        if self.use_input:
            if self.input_at_top:
                pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(self.s) + self.Win_z(self.prev_s))
            else:
                pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(self.s) + self.Win_z(u))
        else:
            pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(self.s))
                
        pred_x = self.Wout_z(self.z)

        err_s = self.s - pred_s        
        err_z = self.z - pred_z
        err_x = x - pred_x
        
        return err_s, err_z, err_x

    def update_nodes(self, x, u=None, inf_lr=0.05, update_x=False):

        err_s, err_z, err_x = self.update_errs(x, u)
        delta_z = err_z - torch.matmul(err_x, self.Wout_z.weight.detach().clone())
        self.z -= inf_lr * delta_z
        delta_s = err_s - torch.matmul(self.nonlin.deriv(self.v_z) * err_z, self.Wout_s.weight.detach().clone())
        self.s -= inf_lr * delta_s
        if update_x:
            delta_x = err_x
            x -= inf_lr * delta_x

    def inference(self, inf_iters, inf_lr, x, u=None, update_x=False):
        """prev_z should be set up outside the inference, from the previous timestep
        After every time step, we change prev_z to self.z
        """
        with torch.no_grad():
            # initialize the current hidden state with a forward pass
            self.s, self.z, _ = self.forward(u)

            # update the values nodes
            for i in range(inf_iters):
                self.update_nodes(x, u, inf_lr, update_x)

    def update_grads(self, x, u):
        """x: input at a particular timestep in stimulus
        
        Could add some sparse penalty to weights
        """
        err_s, err_z, err_x = self.update_errs(x, u)
        self.hidden_loss = torch.sum(err_s ** 2) + torch.sum(err_z ** 2)
        self.obs_loss = torch.sum(err_x ** 2)
        energy = self.hidden_loss + self.obs_loss
        return energy


class TemporalPCL3(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, batch_size=1, nonlin='tanh', bias=True, use_input=True, input_at_top=False, freeze_weights=None, seed=None):
        """Multi-layer tPC class, using autograd
        3-layer tPC network, with recurrence in all layers
        """
        super(TemporalPCL3, self).__init__()
        if seed is not None:
            torch.manual_seed(seed) 
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.use_input = use_input
        self.input_at_top = input_at_top
        self.n_layers = 3
        self.reset_hidden = False
        self.freeze_weights = freeze_weights

        # Initialise weights
        if self.input_at_top:
            self.Win_q = nn.Linear(input_size, hidden_size, bias=bias)
            self.Wr_q = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_q = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Win_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wr_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Win_z = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wr_z = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_z = nn.Linear(hidden_size, output_size, bias=bias)
        else:
            self.Win_q = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wr_q = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_q = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Win_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wr_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_s = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Win_z = nn.Linear(input_size, hidden_size, bias=bias)
            self.Wr_z = nn.Linear(hidden_size, hidden_size, bias=bias)
            self.Wout_z = nn.Linear(hidden_size, output_size, bias=bias)

        # Initialise dynamic variables and losses
        self.v_q = torch.zeros((self.batch_size, self.hidden_size))
        self.q = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_q = torch.zeros((self.batch_size, self.hidden_size))
        self.v_s = torch.zeros((self.batch_size, self.hidden_size))
        self.s = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_s = torch.zeros((self.batch_size, self.hidden_size))
        self.v_z = torch.zeros((self.batch_size, self.hidden_size))  
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))  
        self.hidden_loss = None
        self.obs_loss = None

        if nonlin == 'linear':
            self.nonlin = Linear()
        elif nonlin == 'tanh':
            self.nonlin = Tanh()
        else:
            raise ValueError("no such nonlinearity!")      

        # Freeze weights in top layer
        if freeze_weights == 'top':                                                      
            for name, param in self.named_parameters():
                if name not in ['Win_z.weight', 'Wr_z.weight', 'Wout_z.weight', 
                                'Win_z.bias', 'Wr_z.bias', 'Wout_z.bias']:
                    param.requires_grad = False  

        # Freeze weights in bottom layer                                                      
        elif freeze_weights == 'bottom':
            for name, param in self.named_parameters():
                if name not in ['Win_s.weight', 'Wr_s.weight', 'Wout_s.weight', 
                                'Win_s.bias', 'Wr_s.bias', 'Wout_s.bias']:
                    param.requires_grad = False  

    def init_hidden(self):
        self.v_q = torch.zeros((self.batch_size, self.hidden_size))
        self.q = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_q = torch.zeros((self.batch_size, self.hidden_size))
        self.v_s = torch.zeros((self.batch_size, self.hidden_size))
        self.s = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_s = torch.zeros((self.batch_size, self.hidden_size))  
        self.v_z = torch.zeros((self.batch_size, self.hidden_size))
        self.z = torch.zeros((self.batch_size, self.hidden_size))
        self.prev_z = torch.zeros((self.batch_size, self.hidden_size))  

    def forward(self, u=None, update_self=True):

        if self.use_input:
            if self.input_at_top:
                pred_vq = self.Wr_q(self.prev_q) + self.Win_q(u)
                pred_q = self.nonlin(pred_vq)
                pred_vs = self.Wr_s(self.prev_s) + self.Wout_q(pred_q) + self.Win_s(self.prev_q)
                pred_s = self.nonlin(pred_vs)
                pred_vz = self.Wr_z(self.prev_z) + self.Wout_s(pred_s) + self.Win_z(self.prev_s)
                pred_z = self.nonlin(pred_vz)
            else:
                pred_vq = self.Wr_q(self.prev_q) + self.Win_q(self.prev_s)
                pred_q = self.nonlin(pred_vq)
                pred_vs = self.Wr_s(self.prev_s) + self.Wout_q(pred_q) + self.Win_s(self.prev_z)
                pred_s = self.nonlin(pred_vs)
                pred_vz = self.Wr_z(self.prev_z) + self.Wout_s(pred_s) + self.Win_z(u)
                pred_z = self.nonlin(pred_vz)
        else:
            pred_q = self.nonlin(self.Wr_q(self.prev_q))
            pred_s = self.nonlin(self.Wr_s(self.prev_s) + self.Wout_q(pred_q))
            pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(pred_s))

        pred_x = self.Wout_z(pred_z) 

        # Cache the predicted state, but keep the return signature unchanged
        if update_self:
            self.v_q = pred_vq
            self.v_s = pred_vs
            self.v_z = pred_vz
        
        return pred_q, pred_s, pred_z, pred_x

    def update_errs(self, x, u=None):

        pred_q, _, _, _ = self.forward(u, update_self=False)

        if self.use_input:
            if self.input_at_top:
                pred_s = self.nonlin(self.Wr_s(self.prev_s) + self.Wout_q(self.q) + self.Win_s(self.prev_q)) 
                pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(self.s) + self.Win_z(self.prev_s))
            else:
                pred_s = self.nonlin(self.Wr_s(self.prev_s) + self.Wout_q(self.q) + self.Win_s(self.prev_z))
                pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(self.s) + self.Win_z(u))
        else:
            pred_s = self.nonlin(self.Wr_s(self.prev_s) + self.Wout_q(self.q))
            pred_z = self.nonlin(self.Wr_z(self.prev_z) + self.Wout_s(self.s))

        pred_x = self.Wout_z(self.z)

        err_q = self.q - pred_q
        err_s = self.s - pred_s        
        err_z = self.z - pred_z
        err_x = x - pred_x
        
        return err_q, err_s, err_z, err_x

    def update_nodes(self, x, u=None, inf_lr=0.05, update_x=False):

        err_q, err_s, err_z, err_x = self.update_errs(x, u)
        delta_z = err_z - torch.matmul(err_x, self.Wout_z.weight.detach().clone())
        self.z -= inf_lr * delta_z
        delta_s = err_s - torch.matmul(self.nonlin.deriv(self.v_z) * err_z, self.Wout_s.weight.detach().clone())
        self.s -= inf_lr * delta_s
        delta_q = err_q - torch.matmul(self.nonlin.deriv(self.v_s) * err_s, self.Wout_q.weight.detach().clone())
        self.q -= inf_lr * delta_q
        if update_x:
            delta_x = err_x
            x -= inf_lr * delta_x

    def inference(self, inf_iters, inf_lr, x, u=None, update_x=False):
        """prev_z should be set up outside the inference, from the previous timestep
        After every time step, we change prev_z to self.z
        """
        with torch.no_grad():
            # initialize the current hidden state with a forward pass
            self.q, self.s, self.z, _ = self.forward(u)

            # update the values nodes
            for i in range(inf_iters):
                self.update_nodes(x, u, inf_lr, update_x)

    def update_grads(self, x, u):
        """x: input at a particular timestep in stimulus
        
        Could add some sparse penalty to weights
        """
        err_q, err_s, err_z, err_x = self.update_errs(x, u)
        self.hidden_loss = torch.sum(err_q ** 2) + torch.sum(err_s ** 2) + torch.sum(err_z ** 2)
        self.obs_loss = torch.sum(err_x ** 2)
        energy = self.hidden_loss + self.obs_loss
        return energy
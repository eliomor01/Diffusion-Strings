import torch
from torch.nn.functional import normalize
from torch import vmap

def batch_trace(matrices):
    """Return the trace of each matrix in a batch."""
    return torch.diagonal(matrices, dim1=-2, dim2=-1).sum(dim=-1)

class MultivariateGaussianMixture_Analytical:
    def __init__(self,weights, locs, vars, tol=1e-9):
        """Initialize an analytically tractable Gaussian-mixture interpolant."""
        self.weights = normalize(torch.abs(weights), 1, 0)
        self.d = locs.shape[1]
        self.means = locs
        self.vars = vars
        self.tol = tol
        self.prepare_vec_fcts()

    def _single_log_prob(self, x, t):
        """Evaluate the log density of the interpolated mixture at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        p = torch.sum(ren_coefs * self.weights * probs)
        return torch.log(p+self.tol)

    def _single_score(self, x, t):
        """Evaluate the score of the interpolated mixture at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        return (
           -torch.sum(precoeffs* trans, 0)
        )
    
    def _single_b(self, x, t):
        """Evaluate the stochastic-interpolant drift at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        genx = x.unsqueeze(0).expand(trans.shape)
        return (
           torch.sum(precoeffs * (genx - (1-t) * trans), 0)/t
        )
    
    def _single_grad_score(self, x, t):
        """Evaluate the Jacobian of the score at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars) # \Sigma
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t #x-\mu
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1) #\Sigma(x-\mu)
        met = torch.sum(xdisp*trans,-1).squeeze() #(x-\mu)^T\Sigma(x-\mu)
        probs = torch.exp(-met / 2) #exp(-(x-\mu)^T\Sigma(x-\mu)/2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        mscore = torch.sum(precoeffs* trans, 0) #-s_t(x)
        qsc = torch.tensordot(mscore,mscore,0) #s_t(x)s_t(x)^T
        qtr = torch.bmm(trans[:,:,torch.newaxis],trans[:,torch.newaxis,:]) - invvars #Sigma s s^T Sigma ^T
        precoeffs2 = precoeffs.unsqueeze(-1).expand(qtr.shape)
        return  -qsc + torch.sum(precoeffs2* qtr, 0)
    
    def _single_grad_div_score(self, x, t):
        """Evaluate the gradient of the score divergence at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars) # \Sigma
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t #x-\mu
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1) #\Sigma(x-\mu)
        met = torch.sum(xdisp*trans,-1).squeeze() #(x-\mu)^T\Sigma(x-\mu)
        probs = torch.exp(-met / 2) #exp(-(x-\mu)^T\Sigma(x-\mu)/2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        score = -torch.sum(precoeffs* trans, 0) #-s_t(x)
        qsc = torch.tensordot(score,score,0) #s_t(x)s_t(x)^T
        qtr = torch.bmm(trans[:,:,torch.newaxis],trans[:,torch.newaxis,:]) - invvars #Sigma s s^T Sigma ^T
        precoeffs2 = precoeffs.unsqueeze(-1).expand(qtr.shape)
        grad_score = -qsc + torch.sum(precoeffs2* qtr, 0)
        tratrans = torch.bmm(invvars, trans[:, :, torch.newaxis]).squeeze(-1)
        secoeff = (torch.sum(trans*trans,-1) - batch_trace(invvars)).unsqueeze(-1)
        return  -2*torch.matmul(grad_score,score) + torch.sum(precoeffs*(2*tratrans - secoeff*(trans + score.unsqueeze(0))),dim=0)

    def prepare_vec_fcts(self):
        """Create vectorized versions of the single-point analytical functions."""
        self.log_prob = vmap(self._single_log_prob, in_dims=(0,None), out_dims=0)
        self.score = vmap(self._single_score, in_dims=(0,None), out_dims=0)
        self.b = vmap(self._single_b, in_dims=(0,None), out_dims=0)
        self.grad_score = vmap(self._single_grad_score, in_dims=(0,None), out_dims=0)
        self.grad_div_score = vmap(self._single_grad_div_score, in_dims=(0,None), out_dims=0)
        
        
class GMM_itp_rugged:
    def __init__(self,weights, locs, vars, k, r, tol=1e-9):
        """Initialize a Gaussian-mixture interpolant with sinusoidal ruggedness."""
        self.weights = normalize(torch.abs(weights), 1, 0)
        self.d = locs.shape[1]
        self.means = locs
        self.vars = vars
        self.tol = tol
        self.nmix = len(weights)
        self.k = k
        self.r = r
        self.prepare_vec_fcts()

    def _single_log_prob(self, x, t):
        """Evaluate the rugged log density at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        p = torch.sum(ren_coefs * self.weights * probs)
        return torch.log(p+self.tol) + self.r*torch.sum(torch.sin(self.k*x))*t
    
    def _single_prob(self, x, t):
        """Evaluate the rugged density at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        return torch.sum(ren_coefs * self.weights * probs)*torch.exp(self.r*torch.sum(torch.sin(self.k*x))*t)


    def _single_score(self, x, t):
        """Evaluate the score of the rugged interpolant at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        return (
           -torch.sum(precoeffs* trans, 0) +  self.r*torch.sum(self.k*torch.cos(self.k*x),dim=0)*t
        )
    
    def _single_b(self, x, t):
        """Evaluate the stochastic-interpolant drift of the rugged model at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1)
        met = torch.sum(xdisp*trans,-1).squeeze()
        probs = torch.exp(-met / 2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        genx = x.unsqueeze(0).expand(trans.shape)
        return (
           torch.sum(precoeffs * (genx - (1-t) * trans), 0)/t + (1-t)*self.r*torch.sum(self.k*torch.cos(self.k*x),dim=0)
        )
    
    def _single_grad_score(self, x, t):
        """Evaluate the Jacobian of the rugged score at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t #x-\mu
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1) #\Sigma(x-\mu)
        met = torch.sum(xdisp*trans,-1).squeeze() #(x-\mu)^T\Sigma(x-\mu)
        probs = torch.exp(-met / 2) #exp(-(x-\mu)^T\Sigma(x-\mu)/2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        mscore = torch.sum(precoeffs* trans, 0) #-s_t(x)
        qsc = torch.tensordot(mscore,mscore,0) #s_t(x)s_t(x)^T
        qtr = torch.bmm(trans[:,:,torch.newaxis],trans[:,torch.newaxis,:]) - invvars #Sigma s s^T Sigma ^T
        precoeffs2 = precoeffs.unsqueeze(-1).expand(qtr.shape)
        return  -qsc + torch.sum(precoeffs2* qtr, 0)
    
    def _single_grad_div_score(self, x, t):
        """Evaluate the gradient of the rugged score divergence at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))
        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t #x-\mu
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1) #\Sigma(x-\mu)
        met = torch.sum(xdisp*trans,-1).squeeze() #(x-\mu)^T\Sigma(x-\mu)
        probs = torch.exp(-met / 2) #exp(-(x-\mu)^T\Sigma(x-\mu)/2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0).unsqueeze(-1).expand(trans.shape)
        score = -torch.sum(precoeffs* trans, 0) #-s_t(x)
        qsc = torch.tensordot(score,score,0) #s_t(x)s_t(x)^T
        qtr = torch.bmm(trans[:,:,torch.newaxis],trans[:,torch.newaxis,:]) - invvars #Sigma s s^T Sigma ^T
        precoeffs2 = precoeffs.unsqueeze(-1).expand(qtr.shape)
        grad_score = -qsc + torch.sum(precoeffs2* qtr, 0)
        tratrans = torch.bmm(invvars, trans[:, :, torch.newaxis]).squeeze(-1)
        secoeff = (torch.sum(trans*trans,-1) - batch_trace(invvars)).unsqueeze(-1)
        return  -2*torch.matmul(grad_score,score) + torch.sum(precoeffs*(2*tratrans - secoeff*(trans + score.unsqueeze(0))),dim=0)

    def _single_dt_log_prob(self, x, t):
        """Evaluate the time derivative of the rugged log density at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))

        dotvars = 2*self.vars*t - 2*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device)
        dotinvvars = torch.bmm(torch.bmm(invvars, invvars),dotvars)
        dotmu = self.means

        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t #x-\mu
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1) #\Sigma(x-\mu)
        met = torch.sum(xdisp*trans,-1).squeeze() #(x-\mu)^T\Sigma(x-\mu)
        probs = torch.exp(-met / 2) #exp(-(x-\mu)^T\Sigma(x-\mu)/2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0)

        mudottrans = torch.sum(dotmu*trans,-1).squeeze()
        sigdotmet = -torch.sum(xdisp*torch.bmm(dotinvvars, xdisp.unsqueeze(-1)).squeeze(-1),-1).squeeze()/2
        detrterm = batch_trace(torch.bmm(vars,dotinvvars))/(2*torch.sqrt(dets))
        return torch.sum(precoeffs*(mudottrans + sigdotmet + detrterm))
    
    def _single_dt_score(self, x, t):
        """Evaluate the time derivative of the rugged score at one point."""
        vars = (1-t)*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device) + self.vars*t*t
        invvars = torch.linalg.inv(vars)
        dets = torch.det(vars)
        ren_coefs = 1/(torch.sqrt(dets)*(torch.pi*2)**(self.d/2))

        dotvars = 2*self.vars*t - 2*(1-t)*torch.eye(self.d, dtype=x.dtype, device=x.device)
        dotinvvars = torch.bmm(torch.bmm(invvars, invvars),dotvars)
        dotmu = self.means

        xdisp = x.unsqueeze(0).expand(self.means.shape) - self.means*t #x-\mu
        trans = torch.bmm(invvars, xdisp.unsqueeze(-1)).squeeze(-1) #\Sigma(x-\mu)
        met = torch.sum(xdisp*trans,-1).squeeze() #(x-\mu)^T\Sigma(x-\mu)
        probs = torch.exp(-met / 2) #exp(-(x-\mu)^T\Sigma(x-\mu)/2)
        precoeffs = normalize(ren_coefs * self.weights * probs, 1, 0)

        mudottrans = torch.sum(dotmu*trans,-1).squeeze()
        sigdotmet = -torch.sum(xdisp*torch.bmm(dotinvvars, xdisp.unsqueeze(-1)).squeeze(-1),-1).squeeze()/2
        detrterm = batch_trace(torch.bmm(vars,dotinvvars))/(2*torch.sqrt(dets))

        fstp =  -precoeffs*(mudottrans + sigdotmet + detrterm).view(self.nmix,1)*trans
        scnd = precoeffs.view(self.nmix,1)*torch.bmm(invvars, dotmu.unsqueeze(-1)).squeeze(-1)
        thrd = -self._single_dt_log_prob(x,t)*self._single_score(x,t)
        return torch.sum(fstp + scnd,dim=0) + thrd

    def prepare_vec_fcts(self):
        """Create vectorized versions of the rugged single-point functions."""
        self.prob = vmap(self._single_prob, in_dims=(0,None), out_dims=0)
        self.log_prob = vmap(self._single_log_prob, in_dims=(0,None), out_dims=0)
        self.score = vmap(self._single_score, in_dims=(0,None), out_dims=0)
        self.b = vmap(self._single_b, in_dims=(0,None), out_dims=0)
        self.grad_score = vmap(self._single_grad_score, in_dims=(0,None), out_dims=0)
        self.grad_div_score = vmap(self._single_grad_div_score, in_dims=(0,None), out_dims=0)
        self.dt_log_prob = vmap(self._single_dt_log_prob, in_dims=(0,None), out_dims=0)
        self.dt_score = vmap(self._single_dt_score, in_dims=(0,None), out_dims=0)

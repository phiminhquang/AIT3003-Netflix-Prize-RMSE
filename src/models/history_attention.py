"""Multi-head query-to-history attention on train-only movie residuals."""
import torch
from torch import nn


class HistoryAttention(nn.Module):
    def __init__(self,n_movies,dim=32,heads=4):
        super().__init__()
        self.query=nn.Embedding(n_movies,dim)
        self.key=nn.Embedding(n_movies,dim)
        self.heads=heads
        self.width=dim//heads
        self.log_decay=nn.Parameter(torch.full((heads,),-2.0))
        self.mix=nn.Parameter(torch.full((heads,),1/heads))
        nn.init.normal_(self.query.weight,std=.2)
        nn.init.normal_(self.key.weight,std=.2)

    def forward(self,movie,hist_movie,residual,delta,valid):
        n,length=hist_movie.shape
        q=self.query(movie).view(n,1,self.heads,self.width)
        k=self.key(hist_movie).view(n,length,self.heads,self.width)
        logits=(q*k).sum(-1)/self.width**.5
        logits=logits-self.log_decay.exp()*torch.log1p(delta.float().abs()).unsqueeze(-1)
        mask=(valid & (hist_movie!=movie[:,None]))[:,:,None]
        # For an entirely masked history all contributions must be exactly zero.
        w=torch.softmax(logits.masked_fill(~mask,-1e4),dim=1)*mask
        return ((w*residual[:,:,None]).sum(1)*self.mix).sum(-1)

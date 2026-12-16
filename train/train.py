import json, base64, time
import numpy as onp
import autograd.numpy as np
from autograd import grad

POEMS=[('静夜思','李白','床前明月光，疑是地上霜。举头望明月，低头思故乡。'),
('春晓','孟浩然','春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。'),
('登鹳雀楼','王之涣','白日依山尽，黄河入海流。欲穷千里目，更上一层楼。'),
('相思','王维','红豆生南国，春来发几枝。愿君多采撷，此物最相思。'),
('鹿柴','王维','空山不见人，但闻人语响。返景入深林，复照青苔上。'),
('江雪','柳宗元','千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。'),
('悯农','李绅','锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。'),
('寻隐者不遇','贾岛','松下问童子，言师采药去。只在此山中，云深不知处。')]
assert all(len(p[2])==24 for p in POEMS)
chars=[]
for _,_,t in POEMS:
    for c in t:
        if c not in chars: chars.append(c)
# 标点放最前，其余按出现顺序
vocab=['，','。']+[c for c in chars if c not in '，。']
V=len(vocab);idx={c:i for i,c in enumerate(vocab)}
d,H,FF,T,NB=16,2,64,16,2;dk=d//H
print('V',V)
# 训练窗口：每首诗任意位置起步，最长 16 个字
xs,ys,ms=[],[],[]
for _,_,t in POEMS:
    ids=[idx[c] for c in t]
    for s in range(len(ids)-1):
        L=min(T,len(ids)-1-s)
        x=ids[s:s+L]+[0]*(T-L);y=ids[s+1:s+1+L]+[0]*(T-L);m=[1]*L+[0]*(T-L)
        xs.append(x);ys.append(y);ms.append(m)
X=onp.array(xs);Y=onp.array(ys);Mk=onp.array(ms,float)
print('windows',len(X),'targets',int(Mk.sum()))
rng=onp.random.default_rng(7)
def init():
    p={'E':rng.normal(0,.6,(V,d)),'P':rng.normal(0,.15,(T,d)),'WU':rng.normal(0,1/onp.sqrt(d),(d,V))}
    for b in range(NB):
        for k in ['Wq','Wk','Wv','Wo']:p[f'{k}{b}']=rng.normal(0,1/onp.sqrt(d),(d,d))
        p[f'W1{b}']=rng.normal(0,1/onp.sqrt(d),(d,FF));p[f'b1{b}']=onp.zeros(FF)
        p[f'W2{b}']=rng.normal(0,1/onp.sqrt(FF),(FF,d));p[f'b2{b}']=onp.zeros(d)
    return p
def ln(x):
    mu=np.mean(x,-1,keepdims=True);va=np.mean((x-mu)**2,-1,keepdims=True)
    return (x-mu)/np.sqrt(va+1e-5)
causal=onp.triu(onp.ones((T,T)),1)
def forward(p,tok,keep=False):
    n=tok.shape[-1]
    x=p['E'][tok]+p['P'][:n]
    st=[x];att=[];hid=[]
    for b in range(NB):
        h=ln(x);outs=[];As=[]
        for k in range(H):
            sl=slice(k*dk,(k+1)*dk)
            q=h@p[f'Wq{b}'][:,sl];kk=h@p[f'Wk{b}'][:,sl];v=h@p[f'Wv{b}'][:,sl]
            s=q@np.swapaxes(kk,-1,-2)/np.sqrt(dk)
            s=s-1e9*causal[:n,:n]
            e=np.exp(s-np.max(s,-1,keepdims=True));a=e/np.sum(e,-1,keepdims=True)
            outs.append(a@v);As.append(a)
        x=x+np.concatenate(outs,-1)@p[f'Wo{b}'];st.append(x)
        h=ln(x);hh=np.maximum(0,h@p[f'W1{b}']+p[f'b1{b}'])
        x=x+hh@p[f'W2{b}']+p[f'b2{b}'];st.append(x)
        att.append(As);hid.append(hh)
    logits=ln(x)@p['WU']
    return (logits,st,att,hid) if keep else logits
def loss(p):
    lg=forward(p,X)
    lg=lg-np.max(lg,-1,keepdims=True);lp=lg-np.log(np.sum(np.exp(lg),-1,keepdims=True))
    nll=-onp.take_along_axis(onp.zeros(1),onp.zeros(1,int),0) if False else None
    oh=onp.eye(V)[Y]
    return -np.sum(lp*oh*Mk[...,None])/Mk.sum()
g=grad(loss)
p=init();names=list(p)
mo={k:onp.zeros_like(v) for k,v in p.items()};ve={k:onp.zeros_like(v) for k,v in p.items()}
SNAP=[0,20,60,150,400,1200];STEPS=1200
snaps=[];curve=[]
def b64q(a):
    a=onp.asarray(a,onp.float64);s=float(onp.abs(a).max()) or 1.0
    q=onp.round(a/s*32767).astype('<i2')
    return [s/32767,list(a.shape),base64.b64encode(q.tobytes()).decode()]
def dequant(e):
    s,shape,b=e;return (onp.frombuffer(base64.b64decode(b),'<i2').astype(onp.float64)*s).reshape(shape)
def pca(Z,k=3):
    mu=Z.mean(0);U,S,Vt=onp.linalg.svd(Z-mu,full_matrices=False);return mu,Vt[:k],S[:k]**2/onp.sum(S**2)
def snapshot(step):
    L=float(loss(p))
    W={k:b64q(v) for k,v in p.items()}
    pq={k:dequant(W[k]) for k in W}   # 用量化后的权重算投影，和浏览器一致
    mu,comp,ev=pca(pq['E']);emb=((pq['E']-mu)@comp.T)
    _,st,_,_=forward(pq,X,keep=True)
    R=onp.concatenate([onp.asarray(s)[Mk>0] for s in st]);rmu,rcomp,rev=pca(R)
    snaps.append({'step':step,'loss':round(L,4),'W':W,'emb':onp.round(emb,3).tolist(),'embVar':onp.round(ev,3).tolist(),
                  'res':{'mean':onp.round(rmu,5).tolist(),'comp':onp.round(rcomp,5).tolist(),'var':onp.round(rev,3).tolist()}})
    print('snap',step,'loss',round(L,4))
t0=time.time();lr0=.01
for step in range(STEPS+1):
    if step in SNAP:snapshot(step)
    if step==STEPS:break
    gr=g(p);lr=lr0*(0.5*(1+onp.cos(onp.pi*step/STEPS))*.9+.1)
    for k in p:
        mo[k]=.9*mo[k]+.1*gr[k];ve[k]=.999*ve[k]+.001*gr[k]**2
        mh=mo[k]/(1-.9**(step+1));vh=ve[k]/(1-.999**(step+1))
        p[k]=p[k]-lr*mh/(onp.sqrt(vh)+1e-8)
    if step%10==0:curve.append([step,round(float(loss(p)),4)])
print('train time',round(time.time()-t0,1))
# 用最后一个快照（量化后）做核对：贪心续写 + 一个提示词的前 5 个概率
pq={k:dequant(snaps[-1]['W'][k]) for k in snaps[-1]['W']}
def probs(pr,txt):
    tok=onp.array([idx[c] for c in txt]);lg=onp.asarray(forward(pr,tok))[-1];e=onp.exp(lg-lg.max());return e/e.sum()
def gen(pr,txt,n):
    for _ in range(n):
        if len(txt)>=T:break
        txt+=vocab[int(onp.argmax(probs(pr,txt[-T:])))]
    return txt
chk={}
for pr_ in ['床前','春眠不觉','白日依山尽，','举头望','孤舟','只在此山']:
    print(pr_,'->',gen(pq,pr_,16-len(pr_)))
for pr_ in ['床前明月光，疑是地上','举头望明']:
    pv=probs(pq,pr_);top=onp.argsort(-pv)[:5];chk[pr_]=[[vocab[i],round(float(pv[i]),5)] for i in top];print(pr_,chk[pr_])
# 训练前（第 0 步）也看一下
pq0={k:dequant(snaps[0]['W'][k]) for k in snaps[0]['W']}
print('step0:',gen(pq0,'床前',10))
# 全语料的准确率
lg=onp.asarray(forward(pq,X));acc=((lg.argmax(-1)==Y)*Mk).sum()/Mk.sum();print('final acc',round(float(acc),4))
nparams=sum(v.size for v in p.values());print('params',nparams)
out={'vocab':vocab,'cfg':{'d':d,'H':H,'FF':FF,'T':T,'NB':NB,'V':V,'params':int(nparams)},
     'poems':[{'t':a,'a':b,'x':c} for a,b,c in POEMS],'curve':curve,'snaps':snaps,'check':chk,'windows':int(len(X))}
json.dump(out,open('weights.json','w'),ensure_ascii=False,separators=(',',':'))
import os;print('json KB',os.path.getsize('weights.json')//1024)

import json,base64,numpy as np
J=json.load(open('weights.json'));c=J['cfg'];d,H,FF,T,NB=c['d'],c['H'],c['FF'],c['T'],c['NB'];dk=d//H
voc=J['vocab'];idx={ch:i for i,ch in enumerate(voc)}
def dq(e):s,sh,b=e;return (np.frombuffer(base64.b64decode(b),'<i2').astype(float)*s).reshape(sh)
def ln(x):mu=x.mean(-1,keepdims=True);va=((x-mu)**2).mean(-1,keepdims=True);return (x-mu)/np.sqrt(va+1e-5)
def fwd(p,tok):
    n=len(tok);x=p['E'][tok]+p['P'][:n];st=[x]
    for b in range(NB):
        h=ln(x);outs=[]
        for k in range(H):
            sl=slice(k*dk,(k+1)*dk);q=h@p[f'Wq{b}'][:,sl];kk=h@p[f'Wk{b}'][:,sl];v=h@p[f'Wv{b}'][:,sl]
            s=q@kk.T/np.sqrt(dk)-1e9*np.triu(np.ones((n,n)),1);e=np.exp(s-s.max(-1,keepdims=True));a=e/e.sum(-1,keepdims=True);outs.append(a@v)
        x=x+np.concatenate(outs,-1)@p[f'Wo{b}'];st.append(x);h=ln(x);x=x+np.maximum(0,h@p[f'W1{b}']+p[f'b1{b}'])@p[f'W2{b}']+p[f'b2{b}'];st.append(x)
    return st
for s in J['snaps']:
    p={k:dq(v) for k,v in s['W'].items()}
    em=np.abs(np.array(s['emb'])).max()
    mu=np.array(s['res']['mean']);cp=np.array(s['res']['comp'])
    mx=0
    for po in J['poems']:
        tok=[idx[ch] for ch in po['x'][:16]];st=fwd(p,tok)
        for v in st:mx=max(mx,np.abs((v-mu)@cp.T).max(), np.abs((0-mu)@cp.T).max())
    s['emax']=round(float(em),3);s['rmax']=round(float(mx),3)
    print(s['step'],'emax',s['emax'],'rmax',s['rmax'],'embVar',s['embVar'],'resVar',s['res']['var'])
json.dump(J,open('weights.json','w'),ensure_ascii=False,separators=(',',':'))

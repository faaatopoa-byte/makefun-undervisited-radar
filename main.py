import json,math,os,random
F=lambda s:[float(x) for x in s.split(',')]
MU=F("-3.427476,-3.437468,0.004997,0.171666,0.204847,1.123696,0.052467,2.557692,11.931613,0.127312,4.608638,-0.003159,9.273891,0.455682,5.462796,-2.802608,-3.496402,-3.31859,0.294042,-0.290647,0.483269,4.968955")
SD=F("1.778325,1.506672,0.08935,0.911861,0.211708,0.65023,0.029847,0.557381,4.02776,0.333322,1.479524,0.131969,3.085653,0.193915,4.712191,1.712679,1.584038,1.60119,0.652001,0.847277,0.56153,1.41451")
W=F("0.777287,0.562821,-0.200829,0.34099,-0.27504,0.162623,0.041059,0.028593,0.19539,-0.055231,0.542332,0.100781,0.033411,0.000152,0.033295,-0.118645,0.057632,-0.137592,-0.049737,-0.165396,0.040729,-0.065907")
YM=-3.383616
E=lambda x:math.exp(x if x<700 else 700)
def MD(v):
 s=sorted(v);m=len(s)
 if not m:return 0.0
 return s[m//2] if m%2 else (s[m//2-1]+s[m//2])/2
def LF(xs,ys):
 if len(xs)<2:return (ys[0] if ys else 0.0),0.0
 n=len(xs);mx=sum(xs)/n;my=sum(ys)/n;sxx=sum((x-mx)**2 for x in xs)
 if sxx==0:return my,0.0
 b=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sxx
 return my-b*mx,b
def PS(v):
 if len(v)<=1:return 0.0
 m=sum(v)/len(v);return math.sqrt(sum((x-m)**2 for x in v)/len(v))
def SG(z):
 if z>=0:return 1/(1+math.exp(-z))
 e=math.exp(z);return e/(1+e)
def SC(v):
 try:v=float(v)
 except (TypeError,ValueError):return 0.0
 return v if math.isfinite(v) and v>=0 else 0.0
def CG(r):
 if not isinstance(r,dict):return None
 i=r.get("id")
 if not isinstance(i,str) or not i:return None
 v=r.get("visits")
 if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):return None
 d=r.get("daily_visits")
 if not isinstance(d,list) or not d:return None
 d=[SC(x) for x in d];n=len(d);s=r.get("days_since_release")
 s=n if isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) else int(s)
 return i,float(v),SC(r.get("favorites")),SC(r.get("avg_session_min")),s,d
def DR(gs):
 q=[]
 for g in gs:
  d=g[5]
  if g[1]>=25000 and len(d)>=8:
   h=len(d)//2;f=sum(d[:h]);l=sum(d[h:])
   if f>0:q.append(math.log((l+h)/(f+h)))
 return MD(q) if q else 0.0
def FT(g,dr):
 d=g[5];n=len(d);ds=g[4];h=min(n,ds) if ds>=1 else n;hd=d[n-h:];ts=list(range(n-h,n))
 v,fv,se=g[1],g[2],g[3];need=max(1.0,100000-v);npd=need/30
 md=MD(hd);mx=max(hd);im=hd.index(mx);th=max(3*md,md+30)
 bi=[i for i,x in enumerate(hd) if x<=th] or list(range(len(hd)))
 if len(bi)<3:bi=list(range(len(hd)))
 ab,bb=LF([ts[i] for i in bi],[math.log(hd[i]+3) for i in bi])
 lv=max(E(ab+bb*(n-1))-3,0.0)
 aa,ba=LF(ts,[math.log(x+3) for x in hd])
 no=PS([math.log(x+3)-(aa+ba*t) for t,x in zip(ts,hd)])
 sr=math.log(mx/(md+1)+1);sa=(len(hd)-1)-im
 bm=max(E(ab+bb*ts[im])-3,0.0);sx=max(0.0,mx-bm)
 pb=math.log((lv+1)/(npd+1));gn=math.log((hd[-1]+3)/(hd[0]+3))
 fr=fv/v if v else 0.0;ls=math.log(se+1);nw=1.0 if h<=4 else 0.0
 ll=math.log(lv+1);dp=min(28.0,max(0.0,-3.86696744+23.6093924*fr+4.65346885*ls))
 fu=sum(1 for i in range(1,len(hd)) if hd[i]>hd[i-1])/max(1,len(hd)-1)
 mp=math.log((mx+1)/(npd+1));fp=math.log((hd[0]+1)/(npd+1));lp=math.log((hd[-1]+1)/(npd+1))
 bpd=max(bb,0.0)*dp;pxn=pb*nw;st=fr*10+se/20;sf=st*max(0.0,0.05-abs(bb))*20;lf=math.log(fv+1)
 bmc=bb*(h-1)/(h+2) if h<=4 and dr<=0.10 else bb
 if bmc>0:stt=sum(lv*E(bmc*min(k,dp)) for k in range(1,31))
 else:stt=sum(lv*E(bmc*k) for k in range(1,31))
 if mx/(md+1)>6:stt+=sx*{0:1.6,1:0.8,2:0.4,3:0.2}.get(sa,0.1)
 ml=math.log((stt+50)/need)
 return [ml,pb,bb,gn,no,sr,fr,ls,float(h),nw,ll,dr,dp,fu,float(sa),mp,fp,lp,bpd,pxn,sf,lf],ml
def PO(rng,t):
 if t<=0:return 0
 lm=math.exp(-t) if t<700 else 0.0;k=0;p=1.0
 for _ in range(100):
  p*=rng.random();k+=1
  if p<=lm:break
 return k-1
def CL(ps):
 w=[1/math.log2(i+2) for i in range(10)];wp=[0.0]
 for x in w:wp.append(wp[-1]+x)
 top=ps[:30];tail=sum(ps[30:]);ml=min(10,len(ps));hits=[0]*(ml+1)
 rng=random.Random(20261205)
 for _ in range(4000):
  cor=[rng.random()<p for p in top];tot=sum(cor)+PO(rng,tail)
  gn=0.0;gs=[0.0]
  for i in range(ml):
   if cor[i]:gn+=w[i]
   gs.append(gn)
  db=min(tot,10)
  for L in range(ml+1):
   sc=(1.0 if L==0 else 0.0) if tot==0 else (0.0 if L==0 else gs[L]/wp[max(L,db)])
   if sc>=0.2:hits[L]+=1
   if sc>=0.4:hits[L]+=1
   if sc>=0.6:hits[L]+=1
 bl=0;bv=hits[0]
 for L in range(1,ml+1):
  if hits[L]>bv:bv=hits[L];bl=L
 return bl
def SV(sn):
 gr=sn.get("games") if isinstance(sn,dict) else None
 if not isinstance(gr,list):raise ValueError("games")
 gs=[g for g in (CG(r) for r in gr) if g]
 el=[g for g in gs if g[1]<25000]
 if not el:return []
 dr=DR(gs);sc=[]
 for g in el:
  x,ml=FT(g,dr);pr=YM+sum(W[i]*(x[i]-MU[i])/SD[i] for i in range(22))
  sc.append((g[0],pr,SG(-0.514578+1.815464*pr+0.551249*dr*10),ml))
 if len(gr)<20:
  bm=sorted(sc,key=lambda s:(-s[3],s[0]));pk=[s[0] for s in bm if s[3]>0][:10]
  if not pk and bm and bm[0][3]>-0.3:pk=[bm[0][0]]
  return pk
 if dr<-0.11:return []
 rk=sorted(sc,key=lambda s:(-s[1],s[0]))
 if dr>0.10:return [s[0] for s in rk[:10]]
 return [s[0] for s in rk[:CL([s[2] for s in rk])]]
def main():
 idr=os.environ.get("MAKEFUN_INPUT_DIR","/input");odr=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 try:os.makedirs(odr,exist_ok=True);names=sorted(os.listdir(idr))
 except OSError:return
 for nm in names:
  if not nm.endswith(".in"):continue
  try:
   with open(os.path.join(idr,nm),encoding="utf-8") as fh:pk=SV(json.load(fh))
  except Exception:pk=[]
  try:
   with open(os.path.join(odr,nm[:-3]+".out"),"w",encoding="utf-8") as fh:fh.write(json.dumps({"ranked":pk}))
  except OSError:pass
if __name__=="__main__":main()

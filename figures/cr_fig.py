import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Ellipse
from matplotlib import font_manager as fm
from nilearn import datasets
import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
plt.rcParams["font.family"]="WenQuanYi Zen Hei"

Z=24
t=datasets.load_mni152_template(resolution=1); d=t.get_fdata(); A=t.affine
wm=datasets.load_mni152_wm_mask(resolution=1).get_fdata()
k=int(round((np.linalg.inv(A)@[0,0,Z,1])[2]))
sl=d[:,:,k].T; wmsl=gaussian_filter(wm[:,:,k].T.astype(float),1)>0.5
nx,ny=d.shape[0],d.shape[1]
xs=A[0,3]+np.arange(nx); ys=A[1,3]+np.arange(ny)
X,Y=np.meshgrid(xs,ys)

# zones: (name, color, |x|center, ycenter, half-w, half-h, hemis, solid)
Z_=[
 ("紺: 中前頭回後部",            "#1f1f8f",24, 15,6,7,("L","R"),True),
 ("緑: FEF（左のみ）",           "#3a9a4a",21,  1,5,5,("L",),True),
 ("橙: 上頭頂小葉",              "#e08a3c",22,-22,5,7,("L","R"),True),
 ("水色: 下頭頂小葉",            "#3cc0dc",30,-32,5,9,("L","R"),True),
 ("青緑: 楔前部",                "#3a9a96",19,-42,5,6,("L","R"),True),
 ("紫: 後帯状回（少量）",        "#8a3c9a",13,-45,3,3,("L","R"),False),
 ("赤: 後部側頭（上部のみ少量）","#c0392b",34,-46,3,4,("L","R"),False),
]
# radiological convention: patient's right on viewer's left -> display x' = -x
fig=plt.figure(figsize=(13,9.5)); ax=fig.add_axes([0.02,0.08,0.58,0.82]); lax=fig.add_axes([0.62,0.08,0.36,0.82]); lax.axis("off")
ext=[-xs[0],-xs[-1],ys[0],ys[-1]]
ax.imshow(sl,cmap="gray",origin="lower",extent=ext,interpolation="bilinear")
rgba=np.zeros(sl.shape+(4,))
for name,c,xc,yc,hw,hh,hem,solid in Z_:
    col=np.array(matplotlib.colors.to_rgba(c))
    for h in hem:
        sx=-xc if h=="L" else xc        # MNI x
        m=(((X-sx)/hw)**2+((Y-yc)/hh)**2<=1)&wmsl
        if solid:
            rgba[m]=col*[1,1,1,0]+[0,0,0,.85]
        else:
            rgba[m]=col*[1,1,1,0]+[0,0,0,.45]
            ax.add_patch(Ellipse((-sx,yc),2*hw,2*hh,fill=False,ec=c,ls="--",lw=1.5))
ax.imshow(rgba,origin="lower",extent=ext,interpolation="nearest")

# ACR / SCR / PCR guides
for yb in (8,-25):
    for side in (-1,1):
        ax.plot([side*15,side*38],[yb,yb],color="#ffe14d",ls=(0,(2,2)),lw=1.5)
for lab,y in (("ACR",24),("SCR",-8),("PCR",-40)):
    for side in (-1,1):
        ax.text(side*46,y,lab,color="#ffe14d",fontsize=12,ha="center",va="center",fontweight="bold",path_effects=[pe.withStroke(linewidth=3,foreground="k")])
ax.text(-62,62,"R",color="w",fontsize=20,fontweight="bold")
ax.text(56,62,"L",color="w",fontsize=20,fontweight="bold")
ax.set_xlim(-75,75); ax.set_ylim(-108,78); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f"EOAD signature 各領域からの投射線維の corona radiata 通過部位\n(MNI152 軸位断 z = +{Z} mm, 放射線学的表示: 向かって左が右半球)",fontsize=14,y=.98)
hs=[Patch(fc=c,ec=c,alpha=.85 if s else .45,ls="-" if s else "--",label=n) for n,c,*_,s in Z_]
hs.append(Patch(fc="#e8d44d",ec="#e8d44d",alpha=.3,label="黄: 中・下側頭回 — このレベルは通過せず\n　（側頭幹・矢状層を経由）"))
lax.legend(handles=hs,loc="upper left",fontsize=11,frameon=False,labelspacing=1.1,title="皮質領域（元図の色）",title_fontsize=12,alignment="left")
fig.text(.02,.03,"※ 既知の解剖に基づく模式的推定（トラクトグラフィー未施行）。ACR/SCR/PCR の境界（点線）はJHUアトラスの概略位置。破線は通過線維が少量であることを示す。",ha="left",fontsize=9)
plt.savefig("EOAD_corona_radiata.png",dpi=200)

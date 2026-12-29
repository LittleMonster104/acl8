"""Preserve the WPS diagrams and refresh the original two plots from strict QBA data."""
from pathlib import Path
import json
import re
import zlib

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'
OUT = ROOT / 'reports/v51'
DATA = json.loads((ROOT / 'reports/qba/audit-strict.json').read_text('utf8'))['settings']


def update_diagram(name, changes):
    # The original single-page exports use object 7 for page operators, Times CIDs
    # at ASCII-29 and one classic xref section. Do not rasterise their artwork.
    raw = (FIG/(name+'.pdf')).read_bytes()
    page = re.search(rb'\r7 0 obj\r<</Filter /FlateDecode /Length (\d+)>>\r\nstream\r\n', raw)
    end = page.end()+int(page[1])
    stream = zlib.decompress(raw[page.end():end])
    blocks = list(re.finditer(rb'BT\s+(.+?)\s+ET',stream,re.S))
    def text(b):
        return ''.join(chr(int(h,16)+29) for h in re.findall(rb'<(....)>',b))
    allowed = {font:set(''.join(text(m[1]) for m in blocks if b'/FT%d '%font in m[1])) for font in (9,16,24)}
    for i,(original,new,*opts) in sorted(changes.items(),reverse=True):
        m = blocks[i]
        assert text(m[1])==original, (name,i,text(m[1]))
        fm = re.search(rb'/FT(\d+) (\d+) Tf',m[1])
        font, size = map(int,fm.groups())
        if opts:
            x, size = opts
            start = m[1].split(b'0.05 0 0 -0.05')[0]
            y = re.search(rb'([\d.]+) Tm',m[1])[1]
            assert set(new) <= allowed[font], (i,set(new)-allowed[font])
            body = re.sub(rb' \d+ Tf',b' %d Tf'%size,start)+b'0.05 0 0 -0.05 %s %s Tm\r<'%(str(x).encode(),y)
            body += ''.join('%04X'%(ord(ch)-29) for ch in new).encode()+b'>Tj'
        else:
            assert len(original)==len(new)
            chars = iter(new)
            def sub(_):
                ch = next(chars)
                code = b'<%04X>Tj'%(ord(ch)-29)
                if ch in allowed[font]:
                    return code
                assert ch.isdigit() and ch in allowed[9]
                return b' /FT9 %d Tf '%size + code + b' /FT%d %d Tf '%(font,size)
            body = re.sub(rb'<....>Tj',sub,m[1])
        stream = stream[:m.start(1)]+body+stream[m.end(1):]
    packed = zlib.compress(stream,9)
    prefix = raw[:page.start(1)]+str(len(packed)).encode()+raw[page.end(1):page.end()]+packed
    offset = raw.rindex(b'\rxref\r')+1
    pdf = prefix+raw[end:offset]
    table = raw[offset:]
    def fix(m):
        v = int(m[1])
        return b'%010d'%(v+(len(prefix)-end if v>=end else 0))
    table = re.sub(rb'(\d{10})(?= 00000 n)',fix,table)
    table = re.sub(rb'startxref\r\d+',b'startxref\r%d'%len(pdf),table)
    for i,(x,flag) in enumerate(re.findall(rb'(\d{10}) \d{5} ([nf])',table)):
        if flag==b'n':
            assert pdf[int(x):].startswith(b'%d 0 obj'%i)
    (FIG/(name+'_v51.pdf')).write_bytes(pdf+table)


base,_,llm = DATA['Beetle UQ']['systems'].values()
update_diagram('fig0_problem',{
    19:('2.13 labels per answer on average',f"{base['size']:.2f} labels per answer on average"),
    20:('4.25 labels per answer on average',f"{llm['size']:.2f} labels per answer on average"),
    30:('0.897',f"{llm['cov']:.3f}"),31:('0.534',f"{llm['budget']:.3f}"),
    32:('0.887',f"{base['cov']:.3f}"),33:('0.860',f"{base['budget']:.3f}"),
    34:('Qwen ahead by 0.01, not significant','Qwen ahead by 0.02, not significant'),
    35:('RoBERTa ahead by 0.33, significant','RoBERTa ahead by 0.28, significant')})
update_diagram('fig2_overview',{
    31:('question-level shift breaks the coverage guarantee','coverage need not transfer to new questions',740,799),
    54:('stop when mean ','keep mean size',2083,641),55:('set size reaches ','at or below ',2111,641),
    64:('(3) Misranking Test over Whole Questions','(3) Paired Comparisons over Whole Questions',129,920),
    71:('4.000 resamples','4,000 resamples'),77:('no difference','zero difference',1105,690),
    80:('tie','n.s.',1421,559),81:('Decision rule','Example',1646,799),
    82:('misranking','rank change',1634,700),
    96:('0.887',f"{base['cov']:.3f}"),97:('0.897',f"{llm['cov']:.3f}"),99:('tie','n.s.',2492,559),
    102:('0.860',f"{base['budget']:.3f}"),103:('0.534',f"{llm['budget']:.3f}"),
    107:('Coverage alone picks','The two criteria give',2165,641),108:('the wrong grader','different rankings',2184,641)})

mpl.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False})
colors = ['#2f6db5','#259664','#d0631b']
labels = ['RoBERTa-base','Qwen2.5-1.5B','Qwen2.5-7B']
shapes = ['o','s','D','^']
def save(fig,name):
    fig.savefig(FIG/(name+'_v51.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/(name+'.png'),dpi=220)
    plt.close(fig)

fig,ax = plt.subplots(figsize=(3.06,2.48))
fig.subplots_adjust(left=.16,bottom=.16,right=.985,top=.80)
ax.axvspan(.5,3.5,color='.95')
ax.axhline(.9,ls='--',lw=.7,c='.35')
ax.set(ylim=(.46,1.0),xlim=(-.5,3.5),xticks=range(4),xticklabels=[x.replace(' ','\n') for x in DATA],ylabel='Coverage',yticks=np.arange(.5,.95,.1))
for i,a in enumerate(DATA.values()):
    rows=list(a['systems'].values())
    for j,r in enumerate(rows):
        x=i+.24*(j-1)
        ax.plot([x,x],[r['budget'],r['cov']],lw=1.4,c=colors[j])
        for key,fill,sign in [('cov',colors[j],1),('budget','white',-1)]:
            ax.plot(x,r[key],'o',ms=4.5,mew=1.05,mfc=fill,mec=colors[j])
            if r[key]==max(s[key] for s in rows):
                dy=sign*(.023 if i else .026)
                ax.plot(x,r[key]+dy,'^' if sign==1 else 'v',ms=3.2,c='.15',mew=0)
ax.text(0,.984,'UA',ha='center',va='top',fontsize=6.5,style='italic')
ax.text(2,.984,'question-level shift',ha='center',va='top',fontsize=6.5,style='italic')
handles=[Line2D([],[],color=c,lw=2,label=t) for c,t in zip(colors,labels)]
handles.extend(Line2D([],[],marker=m,ms=4,ls='',color='.2',mfc=f,label=t) for m,f,t in [('o','.2','marginal'),('o','white',r'mean $|C|\leq 2$'),('^','.2','best per criterion')])
fig.legend(handles=handles,ncol=3,loc='upper center',handlelength=1.0,columnspacing=.7,handletextpad=.4,fontsize=6.1)
save(fig,'fig1_reliability')

fig,axes=plt.subplots(1,2,figsize=(6.3,2.47))
fig.subplots_adjust(left=.11,right=.99,bottom=.19,top=.79,wspace=.42)
for ax,key,title,ylabel in zip(axes,['cov','budget'],['(a) Ranked by marginal coverage',r'(b) Ranked by $\mathrm{cov}_B$'],['Marginal coverage',r'Coverage at mean $|C|\leq 2$']):
    points=[]
    if key=='cov':ax.axhline(.9,c='.5',ls=':',lw=.7)
    for i,a in enumerate(DATA.values()):
        for j,r in enumerate(a['systems'].values()):
            xy=(r['f1'],r[key]);points.append(xy)
            ax.scatter(*xy,c=colors[j],marker=shapes[i],edgecolors='white',s=28,lw=.4,zorder=3)
    front=[p for p in points if not any(a>=p[0] and b>=p[1] and (a,b)!=p for a,b in points)]
    ax.scatter(*zip(*front),s=69,facecolors='none',edgecolors='.2',lw=.8,zorder=4)
    ax.set(xlabel='macro-F1',ylabel=ylabel,xlim=(.16,.66),ylim=(.83,.955) if key=='cov' else (.46,.98))
    ax.set_title(title,fontsize=8,pad=4)
handles=[Line2D([],[],color=c,lw=2,label=t) for c,t in zip(colors,labels)]
handles.extend(Line2D([],[],marker=m,ms=4,ls='',color='.25',label=t) for m,t in zip(shapes,DATA))
handles.append(Line2D([],[],marker='o',mfc='none',ls='',color='.15',label='non-dominated'))
fig.legend(handles=handles,ncol=8,loc='upper center',fontsize=6.35,handlelength=1.05,handletextpad=.35,columnspacing=.83)
save(fig,'fig3_pareto')

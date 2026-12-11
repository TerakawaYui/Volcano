import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(os.environ.get('VOLCANO_CROSSMATCH_OUT', Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src')]
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs.utils import proj_plane_pixel_scales
from volcano.io import celestial_wcs
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

STARS = Path(os.environ.get('VOLCANO_STARS_DIR', 'data/reference_catalogs'))
ATLAS = STARS/'FITS_visualization'
def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def write(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def coords(rows):
    return SkyCoord(l=[float(r['l']) for r in rows]*u.deg,b=[float(r['b']) for r in rows]*u.deg,frame='galactic')

refs=read('footprint_reference.csv')
rings=read('ring_shell_master.csv')
groups=read('v6_comparison.csv')
pairs=read('all_pairs.csv')
stats=json.loads((OUT/'results.json').read_text())
cr=coords(rings); cg=coords(groups)
# A conservative alias hint. Complete linkage prevents a chain from merging distant sources.
clusters=[]
for i,row in enumerate(rings):
    radius=float(row['radius_arcsec'])
    nearby=set(np.where(cr[i].separation(cr[:i]).arcsec<=4)[0])
    for cluster in clusters:
        if radius>0 and all(j in nearby and row['role']==rings[j]['role'] and 2/3<=float(rings[j]['radius_arcsec'])/radius<=1.5 for j in cluster):
            cluster.append(i); break
    else:
        clusters.append([i])
for k,cluster in enumerate(clusters,1):
    for i in cluster:
        rings[i]['provisional_alias_group']=f'A{k:04}'
        rings[i]['alias_member_count']=len(cluster)
        rings[i]['radius_le_60arcsec']=int(0<float(rings[i]['radius_arcsec'])<=60)
write('ring_shell_master.csv',rings)
write('section2_1_ring_shell_entries.csv',[r for r in rings if r['catalog']!='Bordiu_164'])
byref={r['ref_id']:r for r in refs}
catalog_names={'Mizuno_2010':('MIPSGAL','24 μm 形态 2a/b/c 入总表。1a/b 单列待看。'),
'Richardson_Mehner_2018':('LBV','表 1 银河系段的恒星位置，含候选。'),
'Rosslowe_Crowther_2015':('WR','第七版、2006 增补、2015 附表 321 行，有版本重复。'),
'Parker_2016':('HASH','V/163 银河系 T/L/P/c；子类 r 入环表。'),
'Anderson_2014':('WISE H II','H II 区及候选范围，保留原类别。'),
'Green_2019':('Green SNR','2019 版；明确 S 型入壳表。'),
'Anderson_2017':('THOR','表 1 的 76 个候选；明确 S 型入壳表。'),
'HurleyWalker_2019':('GLEAM','e048 表 1、2 可定位行，含重分类对象。'),
'Dokara_2021':('GLOSTAR','表 2–4；明确 S 型入壳表，含既知和候选。'),
'Ball_2023':('EMU','表 1 的 27 行；正文描述的壳或壳边入表。'),
'Anderson_2025':('SMGPS SNR','五张表；可靠性等级单独定义，缺逐源壳标记。'),
'Bordiu_164':('MeerKAT 164','表 1 样本；使用本地配准中心。')}
urls={r['file']:r['reference_url'] for r in read(STARS/'section2_bibliography.csv')}
urls['Bordiu_164']='https://academic.oup.com/mnras/article/543/4/3708/8277523'
inventory=[]
for c,(name,note) in catalog_names.items():
    inventory.append(dict(catalog=c,label=name,input_records=stats['all'][c],in_footprint=stats['inside'][c],ring_shell_records=sum(r['catalog']==c for r in rings),notes=note,reference=urls[c]))
write('catalog_inventory.csv',inventory)
outside=[r for r in read('all_input_rows.csv') if not r['valid_center_tiles'] and float(r['radius_arcsec'])>0]
co=coords(outside); outer_r=np.array([float(r['radius_arcsec']) for r in outside])
edges=[]
for i,g in enumerate(groups):
    ds=cg[i].separation(co).arcsec
    for j in np.flatnonzero(ds<=outer_r+float(g['radius_arcsec'])):
        edges.append(dict(group_id=g['group_id'],ref_id=outside[j]['ref_id'],catalog=outside[j]['catalog'],name=outside[j]['name'],separation_arcsec=round(ds[j],3),radius_arcsec=outer_r[j]))
edge_ids={e['group_id'] for e in edges}
if edges: write('outside_center_overlaps.csv',edges)
for g in groups:
    g['outside_center_overlap']=int(g['group_id'] in edge_ids)
    g['radius_le_60arcsec']=int(float(g['radius_arcsec'])<=60)
    g['nearest_catalog']=byref[g['nearest_ring_ref']]['catalog']
    g['nearest_ring_name']=byref[g['nearest_ring_ref']]['name']
    g['human_radio_morphology']='';g['human_same_shell']='';g['review_notes']=''
write('v6_comparison.csv',groups)
queue=[g for g in groups if g['status']=='no_flag' and g['outside_center_overlap']==0]
write('priority_review.csv',queue)

pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/simhei.ttf'))
c=canvas.Canvas(str(OUT/'V6_Radio_Ring_Comparison.pdf'),pagesize=(595,842))
c.setTitle('V6 射电环检出与已发表星表的交叉比对')
ink='#142e43'; muted='#445f70'; teal='#007d72'; pale='#eaf3f1'; blue='#246792'; gold='#a26317'
def txt(x,y,s,size=11,color=ink):
    c.setFillColor(HexColor(color)); c.setFont('CN',size); c.drawString(x,y,str(s))
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
def para(y,s,size=11,x=42,width=510):
    line=''
    for char in s:
        if pdfmetrics.stringWidth(line+char,'CN',size)>width:
            txt(x,y,line,size); y-=size+7; line=''
        line+=char
    if line: txt(x,y,line,size);y-=size+7
    return y-9
def page(n,title,sub):
    rect(0,0,595,842,'#fcfdfb');txt(42,795,'MeerKAT  /  G Mosaic      ·      Volcano V6',10,teal)
    txt(42,751,title,24);txt(42,724,sub,10,muted);rect(42,708,511,1,'#bbcec9')
    txt(42,27,'银河系射电环  /  2026-11-23',9,muted);txt(522,27,f'{n} / 5',9,muted)
cat=stats['categories']; n=len(groups)
page(1,'466 个检出中，哪些值得复核？','479 条原始记录合并为 466 组。以下均按组统计，每组只进入一行。')
labels=[('primary','环或壳中心在 4″ 内',teal),('review','环壳近邻或区域重叠',gold),('context_only','仅有其他星表关联',blue),('no_flag','在区域内总表中无提示','#62728f')]
for i,(status,label,color) in enumerate(labels):
    y=658-48*i;txt(44,y,label,12);rect(220,y-2,255*cat[status]/200,12,color);txt(493,y,str(cat[status]),15,color)
y=para(440,f"与论文 164 源直接对照，44 组满足 4″ 条件，另有 422 组在该阈值下未匹配。加入历史环壳及 HASH 快照后，有 {cat['primary']-44} 组额外得到明确环壳条目的中心提示。")
y=para(y,'4″ 命中按来源分别为 MeerKAT 射电环 44 组、MIPSGAL 红外环 19 组、HASH 环形 PN 条目 12 组、射电 SNR 壳 0 组。一组可以对应多个来源。')
y=para(y,f"在 {cat['no_flag']} 个无区内提示的检出中，进一步排查中心落在图外、范围延入图内的大结构后，剩下 {len(queue)} 个优先看片对象。名单保留了逐项记录形态、同壳判定和理由的位置。")
y=para(y,'最终新增数需要逐源确认射电边缘增亮、独立性、文献身份及选择范围。目前支持报告候选增量以及 44 个论文源的中心复现；低表面亮度偏差仍需实测。')
txt(42,133,'4″ 阈值的敏感性',14,teal)
txt(42,104,'中心距上限   '+ '      '.join(f'{t}″ → {sum(float(g["nearest_ring_arcsec"])<=t for g in groups)} 组' for t in (3,4,5,8)),10)
c.showPage()
page(2,'总表收录了哪些形态？','区内按星表中心所在的 FITS 有效像素界定。文献名称可点击打开。')
for x,label in [(42,'文献 / 星表'),(161,'输入'),(208,'区内'),(257,'环壳'),(306,'依据和用途')]: txt(x,675,label,11,teal)
for k,row in enumerate(inventory):
    y=647-k*25
    if k%2==0: rect(40,y-6,516,22,'#eef3f3')
    txt(42,y,row['label'],10);c.linkURL(row['reference'],(41,y-4,156,y+12),relative=0)
    for x,key in [(160,'input_records'),(209,'in_footprint'),(261,'ring_shell_records')]:txt(x,y,row[key],10)
    txt(301,y,row['notes'],8)
y=para(323,f"合计 {len(rings)} 条带形态依据的区内参考记录。其中 {len(rings)-161} 条来自论文引用的星表，另 161 条为论文基准样本。原始 ID、波段或对象类别、中心、半径、原表及 V6 组号均可回查。",11)
y=para(y,'不同星表可描述同一片壳或不同波段的边缘。总表保留各目录原行；同形态类别、中心距≤4″、半径比在 2/3 至 1.5 之间的记录附加可能同源组号。组内两两满足条件，仍需核对图像。')
y=para(y,'WR 采用历史分表重建，2015 附表取到 321 行，作者报告 322 颗；未取得作者当时使用的在线版本。HASH 为 2026 年 CDS 快照，确认 2025 年以前已知须追查各条目的原始文献。')
y=para(y,'GLEAM 使用论文所引 PASA 36 e048。可定位记录含经重分类的非 SNR；未逐幅判读全部 SNR 图像。无逐源环壳证据的对象保留在区域参考表。')
c.showPage()
page(3,'天区与匹配尺度','天区图中每一点代表一个 V6 检出；银经在银心附近连续展开。')
x0,y0,w,h=70,485,470,160
rect(x0,y0,w,h,'#edf2f4')
for la in [-2,-1,0,1,2]:
    yy=y0+(la+2.5)/5*h;rect(x0,yy,w,.5,'#c7d3d8');txt(44,yy-3,str(la),9)
for lo in [-100,-75,-50,-25,0,25,50]:
    xx=x0+(lo+112)/176*w;rect(xx,y0,.5,h,'#c7d3d8');txt(xx-8,y0-18,str(lo),9)
for g in groups:
    lo=(float(g['l'])+180)%360-180
    x=x0+(lo+112)/176*w; y=y0+(float(g['b'])+2.5)/5*h
    c.setFillColor(HexColor(dict((a,col) for a,_,col in labels)[g['status']]));c.circle(x,y,1.65,stroke=0,fill=1)
txt(44,666,'银纬 b（度）',10);txt(425,447,'银经 l（度）',10)
for i,(s,lab,col) in enumerate(labels):rect(45+(i%2)*252,418-(i//2)*19,8,8,col);txt(58+(i%2)*252,418-(i//2)*19,lab,9)
y=para(359,'论文 §2.1 目视搜索 56 个 SMGPS 天区及银心拼图，要求环壁边缘增亮、半径或半长轴≤60″，并叠加已有天体区域排除已知目标。作者明确未给出完备性保证。')
y=para(y,'本地 58 个 G Mosaic 文件覆盖 56 个不同中心银经，另有 1 张银心图。用每张图的 WCS 和首平面逐点检查中心像素有效性。164 个文献源中 161 个中心有效，另 3 个列在全输入表；有效的 161 个中有 4 个配准标为待审。')
y=para(y,'所有 V6 组沿用同一球面中心距阈值。4″ < 距离 ≤ 8″，或中心距不超过两者半径之和，均记录为几何复核；大型壳用外接圆近似。这些关系包含投影重叠、壳内子结构和偶合。')
y=para(y,'466 组均来自 result 级，使用相同的形态验证版本，拟合半径均≤60″。2 个 G Mosaic 分块带错误，独立银心结果缺原运行参数。星表位置精度与波束不同，4″ 复现率不能单独代表识别效率。')
c.showPage()
page(4,'在真实 FITS 中核对环壁','四幅均取自本地射电图。前三幅中的小十字与圆均未绘制，避免把标注误认成发射。')
chosen=[next(g for g in groups if g['primary_roles']=='radio_ring'),next(g for g in groups if 'IR_ring' in g['primary_roles']),queue[0]]
def panel(im,x,y,title,sub):
    c.drawImage(ImageReader(im),x,y,width=178,height=178);txt(x,y-17,title,10);txt(x,y-34,sub,8,muted)
for k,(g,title) in enumerate(zip(chosen,['论文射电环中心匹配','MIPSGAL 红外环中心匹配','优先复核候选'])):
    im=Image.open(ATLAS/'cards'/f"group_{int(g['group_id']):03}.jpg").crop((10,48,410,448))
    x=[71,347,71][k];y=[489,489,215][k]
    panel(im,x,y,f"组 {g['group_id']}  ·  {title}",f"拟合半径 {float(g['radius_arcsec']):.1f}″，最近环中心 {float(g['nearest_ring_arcsec']):.1f}″")
mge=next(r for r in rings if r['name']=='005.5058-00.7281')
path=Path(os.environ.get('VOLCANO_FITS_DIR', 'data/fits'))/'G_Mosaic/G005.5+0.0IFx_Mosaic.fits'
with fits.open(path,memmap=True,do_not_scale_image_data=True) as hd:
    hdu=hd[0];hdr=hdu.header;wcs,_=celestial_wcs(hdr);sky=coords([mge])[0]
    px,py=map(float,wcs.world_to_pixel(sky));scale=np.sqrt(np.prod(proj_plane_pixel_scales(wcs)))*3600
    half=round(60/scale); xx,yy=round(px),round(py)
    plane=np.memmap(path,mode='r',dtype={-32:'>f4',-64:'>f8'}[hdr['BITPIX']],offset=hdu.fileinfo()['datLoc'],shape=(hdr['NAXIS2'],hdr['NAXIS1']))
    a=np.array(plane[yy-half:yy+half+1,xx-half:xx+half+1],float);a[a==hdr.get('BLANK',np.inf)]=np.nan
    lo,hi=np.nanpercentile(a,[1,99.7]);z=np.arcsinh(10*np.clip((a-lo)/(hi-lo),0,1))/np.arcsinh(10)
    im=Image.fromarray(np.uint8(255*np.nan_to_num(z))[::-1]).resize((400,400),Image.Resampling.BICUBIC).convert('RGB')
    d=ImageDraw.Draw(im);unit=400/(a.shape[1]*scale);ln=30*unit
    d.line((375-ln,375,375,375),fill='white',width=4)
panel(im,347,215,'MGE005.5058−00.7281','中心为红外目录位置；白线长 30″。')
near=cg.separation(sky).arcsec;j=int(np.argmin(near))
para(142,f"右下为该 MIPSGAL 2a 源的约 2′ 射电视场，原目录的 30″ 是红外直径。最近 V6 组为 {groups[j]['group_id']}，中心相距 {near[j]:.1f}″。它贡献一条红外环记录，未获得 4″ 内的 V6 对应。图像使用局部 asinh 拉伸，亮度不能跨图比较。",10)
c.showPage()
page(5,'从候选数得到可发表的新增数','把射电形态确认、历史识别和候选体的物理分类分别记录。')
y=667
for title,body in [
('1  先判读射电形态','先隐藏星表标记，检查原始射电切片与较大视场。要求同中心的环壁在多个独立波束上连续或分段可追踪，中心相对变暗；记录半长轴、波束、局部背景及环壁/背景信噪比。分为可信、待定、否决；记录亮源旁瓣、成像伪影或大壳局部等具体理由。'),
('2  再核对是否同一结构','显示星表中心与轮廓，检验角尺度、环壁位置、走向和上下文。点状 WR/LBV 只提示中心星；WISE 或 SNR 的大区域可以包住独立小环。红外/光学有环且射电壳一致，可报告“已知天体的射电环对应”。'),
('3  明确论文的两个新增量','论文外的可信射电环：在共同有效区域、符合论文形态和尺寸条件、经复核与 164 条不属同一射电环。此前未报道的独立射电环：在前一集合中再查历史射电识别，分出已知天体的新波段形态和没有已知对应的候选。HASH 后续收录要溯源到首次发表日期。'),
('4  验证“系统性遗漏”的依据','将 164 个基准及新增组按半径/波束、环壁表面亮度和局部背景分层。在真实背景中注入不同半径和亮度的环，保持原 V6 检出阈值；用盲审或空白对照估计误检，并报告各层恢复率及不确定度。'),
]:
    txt(42,y,title,14,teal);y=para(y-25,body,11)-14
txt(42,118,'逐源回查',13,teal)
para(95,'v6_comparison.csv 用组号查每个检出；all_pairs.csv 查角距与两侧半径；ring_shell_master.csv 及 footprint_reference.csv 用 ref_id 回到原始目录条目。',10)
c.showPage();c.save()
print('reference aliases',len(clusters),'queue',len(queue),'edge groups',len(edge_ids),'outside pairs',len(edges),'example',groups[j]['group_id'],near[j])

manifest={r['group_id']:r for r in json.loads((ATLAS/'manifest.json').read_text(encoding='utf8'))['cards']}
c=canvas.Canvas(str(OUT/'V6_priority_FITS_atlas.pdf'),pagesize=(595,842))
c.setTitle('V6 优先复核候选 FITS 图册')
cached_wcs={}
count_pages=math.ceil(len(queue)/6)
for index,g in enumerate(queue):
    k=index%6
    if k==0:
        txt(31,800,f'{len(queue)} 个优先复核候选',22)
        txt(31,774,'左图先看射电发射；右图黄线给出 V6 拟合中心与半径。',11,teal)
        txt(31,756,'同一图对共享局部拉伸。保留原 FITS 像素方向；不同目标的亮度不能直接比较。',9,muted)
        txt(30,25,'Volcano V6  /  2026-11-23     ·     按组号排序',9,muted)
        txt(510,25,f'{index//6+1} / {count_pages}',9,muted)
    info=manifest[g['group_id']]; file=info['source_fits']
    if file not in cached_wcs:
        cached_wcs[file]=celestial_wcs(fits.getheader(file))[0]
    wcs=cached_wcs[file]; source=coords([g])[0]
    ring=source.directional_offset_by(np.arange(0,361,3)*u.deg,float(g['radius_arcsec'])*u.arcsec)
    xp,yp=wcs.world_to_pixel(ring);x0,y0,x1,y1=info['bounds']
    raw=Image.open(ATLAS/info['card']).crop((10,48,410,448))
    overlay=raw.copy();pts=list(zip((xp-x0+.5)*400/(x1-x0),400-(yp-y0+.5)*400/(y1-y0)))
    d=ImageDraw.Draw(overlay);d.line(pts,width=2,fill='#ffe359')
    x=31+270*(k%2);y=583-228*(k//2)
    txt(x,y+134,f"组 {g['group_id']}   ·   拟合半径 {float(g['radius_arcsec']):.1f}″",11)
    c.drawImage(ImageReader(raw),x,y,width=120,height=120)
    c.drawImage(ImageReader(overlay),x+124,y,width=120,height=120)
    txt(x,y-16,f"l = {float(g['l']):.4f}°    b = {float(g['b']):+.4f}°",9)
    txt(x,y-32,f"{g['field']}   /   {g['rank']}",8,muted)
    if k==5 or index==len(queue)-1:c.showPage()
c.save()

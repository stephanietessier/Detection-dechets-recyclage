import numpy as np, pandas as pd
from utils import DATA_DIR
np.random.seed(42)
CATEGORIES={
'plastique':((20,25),(450,180),(4,2),(5,3),(1,1),(1,1),(1,1),(10,8),['transparent','bleu','blanc','vert'],['bouteille','emballage','barquette']),
'papier_carton':((35,25),(500,250),(2,1),(.5,.5),(.5,.5),(8,1.5),(1,1),(18,12),['brun','blanc','gris'],['boite','feuille','emballage']),
'métal':((70,35),(300,120),(8,1),(.2,.3),(9,1),(.5,.5),(.5,.5),(5,5),['argent','gris','noir'],['canette','boite','capsule']),
'verre':((180,70),(350,160),(9,1),(8,2),(.5,.5),(.5,.5),(.5,.5),(4,4),['transparent','vert','brun'],['bouteille','pot','fragment']),
'organique':((90,50),(250,130),(2,1.5),(.2,.4),(.2,.3),(.5,.8),(9,1),(70,18),['brun','vert','jaune'],['reste_alimentaire','pelure','feuille']),
'non_recyclable':((55,40),(280,180),(5,2.5),(2,2),(2,2),(2,2),(3,2),(35,25),['mixte','noir','rouge','gris'],['objet_mixte','emballage_sale','fragment'])}
def cn(m,s,lo=0,hi=10): return float(np.clip(np.random.normal(m,s),lo,hi))
rows=[]
for cat,p in CATEGORIES.items():
    for _ in range(160):
        rows.append({'weight_g':max(1,round(np.random.normal(*p[0]),2)),'volume_cm3':max(1,round(np.random.normal(*p[1]),2)),'hardness_score':round(cn(*p[2]),2),'transparency_score':round(cn(*p[3]),2),'metallic_score':round(cn(*p[4]),2),'paper_fiber_score':round(cn(*p[5]),2),'organic_smell_score':round(cn(*p[6]),2),'moisture_percent':round(float(np.clip(np.random.normal(*p[7]),0,100)),2),'color_group':np.random.choice(p[8]),'shape_type':np.random.choice(p[9]),'waste_category':cat})
df=pd.DataFrame(rows).sample(frac=1,random_state=42).reset_index(drop=True)
out=DATA_DIR/'recyclable_waste_fake_dataset.csv'; df.to_csv(out,index=False)
print('Dataset créé:',out); print(df.head())

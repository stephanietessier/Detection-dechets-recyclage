import pandas as pd
from joblib import load
from utils import OUTPUT_DIR
model=load(OUTPUT_DIR/'recyclable_waste_model.joblib')
sample=pd.DataFrame([{'weight_g':22.5,'volume_cm3':480,'hardness_score':4.2,'transparency_score':7.5,'metallic_score':0.8,'paper_fiber_score':0.6,'organic_smell_score':0.4,'moisture_percent':8.0,'color_group':'transparent','shape_type':'bouteille'}])
print('Catégorie prédite:',model.predict(sample)[0])
print(dict(zip(model.classes_,model.predict_proba(sample)[0].round(3))))

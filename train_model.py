import pandas as pd, matplotlib.pyplot as plt
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from utils import DATA_DIR,OUTPUT_DIR
DATA_PATH=DATA_DIR/'recyclable_waste_fake_dataset.csv'
def main():
    df=pd.read_csv(DATA_PATH)
    X=df.drop(columns=['waste_category']); y=df['waste_category']
    cat=['color_group','shape_type']
    num=['weight_g','volume_cm3','hardness_score','transparency_score','metallic_score','paper_fiber_score','organic_smell_score','moisture_percent']
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),('num',StandardScaler(),num)])
    model=Pipeline([('preprocessor',pre),('model',RandomForestClassifier(n_estimators=250,random_state=42,class_weight='balanced'))])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    print('Accuracy:',round(accuracy_score(yte,pred),3)); print(classification_report(yte,pred))
    dump(model,OUTPUT_DIR/'recyclable_waste_model.joblib')
    fig,ax=plt.subplots(figsize=(9,6)); ConfusionMatrixDisplay.from_predictions(yte,pred,ax=ax,xticks_rotation=35)
    plt.title('Matrice de confusion - Déchets recyclables'); plt.tight_layout(); plt.savefig(OUTPUT_DIR/'confusion_matrix.png')
    print('Modèle et graphique sauvegardés dans outputs/')
if __name__=='__main__': main()

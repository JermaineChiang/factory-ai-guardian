import json
from pathlib import Path
from flask import Flask,render_template,request
from ml_core import FEATURES,MODEL_FILES,models,inference
app=Flask(__name__)
LABELS={'logistic_regression':'Logistic Regression','decision_tree':'Decision Tree','random_forest':'Random Forest','gradient_boosting':'Gradient Boosting'}
FIELDS=[('Type','產品類型','select'),('Air temperature [K]','環境溫度 K','number'),('Process temperature [K]','製程溫度 K','number'),('Rotational speed [rpm]','轉速 rpm','number'),('Torque [Nm]','扭力 Nm','number'),('Tool wear [min]','刀具磨耗 min','number')]
DEFAULT={'Type':'L','Air temperature [K]':300,'Process temperature [K]':310,'Rotational speed [rpm]':1500,'Torque [Nm]':40,'Tool wear [min]':120}
@app.route('/',methods=['GET','POST'])
def index():
    path=MODEL_FILES/'metrics.json'
    metrics=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    values=DEFAULT.copy();score=None;result=None;error=None
    name=request.form.get('model','random_forest')
    if request.method=='POST':
        try:
            if metrics is None:raise ValueError('請先執行 python train.py，或 python train.py --demo')
            values['Type']=request.form.get('Type','L')
            if values['Type'] not in ('L','M','H'):raise ValueError('產品類型必須為 L/M/H')
            for k in FEATURES[1:]:
                x=float(request.form[k]);
                if not -100 <= x <= 5000:raise ValueError('輸入數值超出示範範圍')
                values[k]=x
            score,result=inference(name,values)
        except (ValueError,KeyError,FileNotFoundError) as exc:error=str(exc)
    return render_template('index.html',metrics=metrics,fields=FIELDS,values=values,labels=LABELS,selected=name,score=score,result=result,error=error)
if __name__=='__main__':app.run(debug=False,port=5001)

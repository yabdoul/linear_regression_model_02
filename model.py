from sklearn.linear_model import LogisticRegression 
import joblib as  jb   
model =  LogisticRegression(max_iter  = 600 )   

x_train =  jb.load("x_train.pkl")  
y_train =  jb.load("y_train.pkl")  
x_test =  jb.load("x_test.pkl")   
y_test =  jb.load("y_test.pkl")  
model.fit(x_train ,  y_train )   
y_pred =  model.predict(x_test)    
print("accuracy : " ,   model.score(x_test , y_test)) 
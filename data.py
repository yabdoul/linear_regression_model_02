import  pandas as  pd 
from sklearn.preprocessing import LabelEncoder
genderSumb     =   pd.read_csv("gender_submission.csv")   
train_data =  pd.read_csv("train.csv")   
train_data.fillna({"Age":   train_data["Age"].median() , "Embarked" : "S"}  ,  inplace = True ) 
train_data.drop(columns = ["Cabin"] ,  inplace = True  )  
train_data.drop(columns =  ["Name"]  ,  inplace =  True )  
train_data.drop(columns = ["Ticket"] ,  inplace =  True  )   
train_data.drop(columns = ["PassengerId"]  , inplace = True )
le =  LabelEncoder()      
train_data["Sex"]  = le.fit_transform(train_data["Sex"])     
train_data["Embarked"] =  le.fit_transform(train_data["Embarked"])   
train_data =  pd.get_dummies(train_data , columns =  ["Embarked"])
print(train_data.head())   



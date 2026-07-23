print("starting script...")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
import pickle
from pathlib import Path
import pandas as pd
import scipy.stats as stats
from keras import backend as K
from tensorflow import keras
from sklearn.utils import shuffle
from sklearn.model_selection import KFold
import tensorflow as tf
from functools import partial
import keras_tuner
import argparse
import os
from sklearn.preprocessing import StandardScaler

# Dont use GPU
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# seeds
np.random.seed(1111)
tf.random.set_seed(1111)

# Suppress scientific notation
np.set_printoptions(suppress=True)
pd.set_option('display.float_format', lambda x: '%.3f' % x)

# custom scripts
import utils
import models

print("Imports done, loading data...")

# Arguments
parser = argparse.ArgumentParser(description="Training of translation models.")

parser.add_argument("--model_type", type=str, help="Which type of input combination is being ran. Options: utr5,utr5+utr5_struct,..")
parser.add_argument("--model_name", type=str, help="Which model is being trained. Options: Scooter")
parser.add_argument("--no_epochs", type=int, help="How many training epochs",default=1000)
parser.add_argument("--test_fold", type=int, help="Which fold should be held out for testing. Test fold +1 will be used as a validation set")
parser.add_argument("--prefix", type=str, help="String to add to model directory as an additional identifier",default="")
parser.add_argument("--linear_features", nargs="+", help="If not empty, add those features to the dense layers",default = [], required=False)

args = parser.parse_args()

MODEL_TYPE = args.model_type
MODEL_NAME = args.model_name
EPOCHS = args.no_epochs
TEST_FOLD = args.test_fold
LINEAR_FEATURES = args.linear_features

BATCH_SIZE = 64

# apply scaling to ribosome load
SCALING = True

DIRNAME = "Runs/"+MODEL_NAME+"_"+MODEL_TYPE+args.prefix+str(args.linear_features)+"_"+str(TEST_FOLD)

# Shortcuts for m6A-based features
if args.linear_features==["cds_m6A_bins"]:
    LINEAR_FEATURES=["CDS_1","CDS_2","CDS_3","CDS_4","CDS_5","CDS_6","CDS_7","CDS_8","CDS_9","CDS_10"]
elif args.linear_features==["m6A_bins"]:
    LINEAR_FEATURES=["5'UTR_1","5'UTR_2","5'UTR_3","5'UTR_4","5'UTR_5",
                    "CDS_1","CDS_2","CDS_3","CDS_4","CDS_5","CDS_6","CDS_7","CDS_8","CDS_9","CDS_10",
                    "3'UTR_1","3'UTR_2","3'UTR_3","3'UTR_4","3'UTR_5","3'UTR_6","3'UTR_7","3'UTR_8","3'UTR_9","3'UTR_10"]
elif args.linear_features==["[]"]:
    LINEAR_FEATURES=[]

# The dataset with m6A has a bit less genes.
# Use the other one when training without it for perfect reproducibility
if LINEAR_FEATURES==[]:
    DATAPATH = "../BigFiles/HEK293TTLLM.pkl"
else:
    DATAPATH = "../BigFiles/HEKTLLM_m6A_signal.pkl"

# train on mESC dataset instead
if "mouse" in MODEL_TYPE.split("+"):
    DATAPATH = "../BigFiles/mESCTESHAPE.pkl"
    
print(DIRNAME)

print("Loading data... ",DATAPATH)

with open(Path(DATAPATH), 'rb') as handle:
    data = pickle.load(handle)


print("Amount of data points: ",len(data))

folds = [1,2,3,4,5,6,7,8,9,10]

VAL_FOLD = TEST_FOLD+1
VAL_FOLD = 1 if VAL_FOLD==11 else VAL_FOLD

train_folds = [f for f in folds if f!=TEST_FOLD and f!=VAL_FOLD]

train_set = data[data["fold"].isin(train_folds)]
val_set = data[data["fold"]==VAL_FOLD]
test_set = data[data["fold"]==TEST_FOLD]
    
print("Training on folds: ",train_folds)
print("Validation on fold ",VAL_FOLD)
print("Testing on fold ",TEST_FOLD)

zero_padding=False if "tllm" in MODEL_NAME else True

# scale data if needed
if SCALING:
    train_set=train_set.rename(columns={"rl":"unscaled_rl"})
    val_set=val_set.rename(columns={"rl":"unscaled_rl"})
    test_set=test_set.rename(columns={"rl":"unscaled_rl"})

    test_rl = np.array(test_set["unscaled_rl"].tolist()).reshape(-1,1)
    train_rl = np.array(train_set["unscaled_rl"].tolist()).reshape(-1,1)
    val_rl = np.array(val_set["unscaled_rl"].tolist()).reshape(-1,1)

    scaler = StandardScaler()
    scaler.fit(train_rl)
    
    scaled_train_rl = scaler.transform(train_rl)
    scaled_val_rl = scaler.transform(val_rl)
    scaled_test_rl = scaler.transform(test_rl)
    
    train_set["rl"]=scaled_train_rl.ravel().tolist()
    val_set["rl"]=scaled_val_rl.ravel().tolist()
    test_set["rl"]=test_rl.ravel().tolist()
    
# Create model and encoding function depending on model type
out_encoding_fn = utils.DataFrameExtractor("rl", method="direct")

# Infer configuration from model type string
utr5=True if "utr5" in MODEL_TYPE.split("+") else False
utr3=True if "utr3" in MODEL_TYPE.split("+") else False
cds=True if "cds" in MODEL_TYPE.split("+") else False
entire_cds=True if "entire_cds" in MODEL_TYPE.split("+") else False
utr5_struct=True if "utr5_struct" in MODEL_TYPE.split("+") else False
utr3_struct=True if "utr3_struct" in MODEL_TYPE.split("+") else False
utr3andcds=True if "utr3andcds" in MODEL_TYPE.split("+") else False
cds_struct=True if "cds_struct" in MODEL_TYPE.split("+") else False
utr5_input_size=4
utr3_input_size=4
if "utr55hot" in MODEL_TYPE.split("+"):
    utr5_input_size=5
if "utr35hot" in MODEL_TYPE.split("+"):
    utr3_input_size=5 
if "utr55hotDMS" in MODEL_TYPE.split("+"):
    utr5_input_size=6 
if "utr35hotDMS" in MODEL_TYPE.split("+"):
    utr3_input_size=6
min_len=None
zero_padding=False if "tllm" in MODEL_NAME else True
truncate=True if "Optimus" in MODEL_NAME else False
double_truncate = True if "Small" in MODEL_NAME else False


print("....Model configuration.....")
print("utr5: ",utr5)
print("utr3: ",utr3)
print("cds: ",cds)
print("entire_cds: ",entire_cds)
print("utr5_struct: ",utr5_struct)
print("utr3_struct: ",utr3_struct)
print("utr3andcds: ",utr3andcds)
print("cds_struct: ",cds_struct)
print("utr5_input_size: ",utr5_input_size)
print("utr3_input_size: ",utr3_input_size)
print("zero padding: ",zero_padding)
print("truncate: ",truncate)
print("double_truncate: ",double_truncate)
print("linear_features: ",LINEAR_FEATURES)

print("............................")


one_hot_fn = utils.OneHotEncoder(utr5=utr5,
                           utr3=utr3,
                           utr3andcds=utr3andcds,
                           cds=cds,
                           utr5_struct=utr5_struct,
                           utr3_struct=utr3_struct,
                           cds_struct=cds_struct,
                           min_len=None,
                            utr5_input_size=utr5_input_size,
                            utr3_input_size=utr3_input_size,
                            zero_padding=zero_padding,
                            truncate=truncate,
                            cross_attention_experiment=double_truncate,
                            linear_features=LINEAR_FEATURES,
                            entire_cds=entire_cds)


train_generator = utils.DataSequence(train_set, encoding_functions=[one_hot_fn], 
                                    output_encoding_fn=out_encoding_fn, shuffle=True, batch_size=BATCH_SIZE)
val_generator = utils.DataSequence(val_set, encoding_functions=[one_hot_fn], 
                                    output_encoding_fn=out_encoding_fn, shuffle=False,batch_size=BATCH_SIZE)

early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

if not os.path.isdir(DIRNAME):
    os.mkdir(DIRNAME)


if MODEL_NAME=="Scooter":
    best_model = models.Scooter(utr5=utr5,
                        utr3=utr3,
                        utr3andcds=utr3andcds,
                        cds=cds,
                        utr5_struct=utr5_struct,
                        utr3_struct=utr3_struct,
                        cds_struct=cds_struct,
                        utr5_input_size=utr5_input_size,
                        utr3_input_size=utr3_input_size,
                        skip_connections=None,
                        linear_features= len(LINEAR_FEATURES)).build()
    
    print(best_model.summary())

history = best_model.fit(train_generator, validation_data = val_generator, epochs=EPOCHS, callbacks=[early_stopping_cb],verbose=2)

# save loss curve
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Model history")
plt.legend(["Train","Val"])
plt.savefig(DIRNAME+"/loss_curve.png")

def evaluate_model(model,data,generator):
    
    ytrue = data["rl"].tolist()
    yhat = model.predict(generator)
    yhat = yhat.reshape(len(ytrue),)
    corr = stats.pearsonr(ytrue,yhat)
    mse = best_model.evaluate(generator)
    return corr,mse

# Save model
best_model.save(DIRNAME+"/best_hp_model.h5")

# Finally, evaluate on held-out test set
test_generator = utils.DataSequence(test_set, encoding_functions=[one_hot_fn], 
                                    output_encoding_fn=out_encoding_fn, shuffle=False,batch_size=BATCH_SIZE)

corr,mse = evaluate_model(best_model,test_set,test_generator)

print("Result on test set: ")
print("Pearson correlation: ",corr[0])
print("P-value", corr[1])
print("Mean squared error", mse)

# Write result into output file
with open(DIRNAME+"/test_set_result.txt","w") as f:
    f.write(DIRNAME+"\n")
    f.write("pearson cc,p-value,mean squared error \n")
    f.write(str(corr[0])+","+str(corr[1])+","+str(mse)+"\n")

corr,mse = evaluate_model(best_model,val_set,val_generator)

print("Result on validation set: ")
print("Pearson correlation: ",corr[0])
print("P-value", corr[1])
print("Mean squared error", mse)

# Also add results on validation set
with open(DIRNAME+"/val_set_result.txt","w") as f:
    f.write(DIRNAME+"\n")
    f.write("pearson cc,p-value,mean squared error \n")
    f.write(str(corr[0])+","+str(corr[1])+","+str(mse)+"\n")



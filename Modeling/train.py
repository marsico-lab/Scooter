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
parser.add_argument("--model_name", type=str, help="Which model is being trained. Options: ScUTR, TranslateLLM, Framepool")
parser.add_argument("--no_epochs", type=int, help="How many training epochs",default=1000)
parser.add_argument("--test_fold", type=int, help="Which fold should be held out for testing. Test fold +1 will be used as a validation set")
parser.add_argument("--prefix", type=str, help="String to add to model directory as an additional identifier",default="")

args = parser.parse_args()

MODEL_TYPE = args.model_type
MODEL_NAME = args.model_name
EPOCHS = args.no_epochs
TEST_FOLD = args.test_fold

BATCH_SIZE = 64

# apply scaling to ribosome load
SCALING = True

train_hyperparams=False if "no_hp_search" in MODEL_TYPE.split("+") else True

DIRNAME = "Runs/"+MODEL_NAME+"_"+MODEL_TYPE+args.prefix+"_"+str(TEST_FOLD)

DATAPATH = "../Data/HEK293TTLLM.pkl"

# train on mESC dataset instead
if "mouse" in MODEL_TYPE.split("+"):
    DATAPATH = "../Data/mESCTESHAPE.pkl"
    
print(DIRNAME)


print("Loading data... ",DATAPATH)

with open(Path(DATAPATH), 'rb') as handle:
    data = pickle.load(handle)

    
def get_nan_ratio(signal):
    nans = 0
    for base in signal:
        if np.isnan(base):
            nans+=1
    return nans/len(signal)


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

    # We keep fold 1 as test set and scale the data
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
m6A=False
m6A_signal=True if "m6A" in MODEL_TYPE.split("+") else False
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
if m6A_signal:
    utr5_input_size+=1
    utr3_input_size+=1
min_len=None
utr5_linear_features=True if "utr5_linear_features" in MODEL_TYPE.split("+") else False
utr3_linear_features=True if "utr3_linear_features" in MODEL_TYPE.split("+") else False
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
print("m6A: ",m6A)
print("m6A signal: ",m6A_signal)
print("utr5_input_size: ",utr5_input_size)
print("utr3_input_size: ",utr3_input_size)
print("utr5_linear_features: ",utr5_linear_features)
print("utr3_linear_features: ",utr3_linear_features)
print("zero padding: ",zero_padding)
print("truncate: ",truncate)
print("double_truncate: ",double_truncate)
print("Hyperparameter training: ",train_hyperparams)
print("............................")


one_hot_fn = utils.OneHotEncoder(utr5=utr5,
                           utr3=utr3,
                           utr3andcds=utr3andcds,
                           cds=cds,
                           utr5_struct=utr5_struct,
                           utr3_struct=utr3_struct,
                           cds_struct=cds_struct,
                           m6A=m6A,
                           min_len=None,
                            utr5_input_size=utr5_input_size,
                            utr3_input_size=utr3_input_size,
                            utr5_linear_features=utr5_linear_features,
                            utr3_linear_features=utr3_linear_features,
                            zero_padding=zero_padding,
                            truncate=truncate,
                            cross_attention_experiment=double_truncate)
                            #m6A_signal=m6A_signal,
                            #entire_cds=entire_cds)


train_generator = utils.DataSequence(train_set, encoding_functions=[one_hot_fn], 
                                    output_encoding_fn=out_encoding_fn, shuffle=True, batch_size=BATCH_SIZE)
val_generator = utils.DataSequence(val_set, encoding_functions=[one_hot_fn], 
                                    output_encoding_fn=out_encoding_fn, shuffle=False,batch_size=BATCH_SIZE)

early_stopping_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

if not os.path.isdir(DIRNAME):
    os.mkdir(DIRNAME)


linear_input_size = None
if utr5_linear_features and utr3_linear_features:
    linear_input_size=14
elif utr5_linear_features or utr3_linear_features:
    linear_input_size=7


if MODEL_NAME=="ScUTR":
    best_model = models.Scooter(utr5=utr5,
                        utr3=utr3,
                        utr3andcds=utr3andcds,
                        cds=cds,
                        utr5_struct=utr5_struct,
                        utr3_struct=utr3_struct,
                        cds_struct=cds_struct,
                        utr5_input_size=utr5_input_size,
                        utr3_input_size=utr3_input_size,
                        m6A=m6A,
                        skip_connections=None,
                        linear_features= linear_input_size).build()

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



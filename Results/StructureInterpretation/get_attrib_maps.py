print("Importing libraries...")
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import random
random.seed(1337)
np.random.seed(1337)
pd.options.mode.chained_assignment = None 
from tqdm import tqdm
import pickle
import seaborn as sns
from keras.models import load_model
import logomaker
import argparse
import os
from keras.layers import Layer
import keras.backend as K
import tensorflow as tf

os.environ["CUDA_VISIBLE_DEVICES"]="-1"

# Arguments
parser = argparse.ArgumentParser(description="Structure interpretation of translation models.")

parser.add_argument("--data", type=str, help="Dataset to be used")
parser.add_argument("--model", type=str, help="Model to be interpreted")
parser.add_argument("--max_nan_ratio", type=float, help="Minimal coverage on icSHAPE for sequences to be interepreted")
parser.add_argument("--seq_col", type=str, help="Which genomic region is being interpreted. Options: utr,utr3,first_100_cds,\
                    utrCOMB,utr3COMB,first_100_cdsCOMB. Add COMB suffix if model has multiple branches")
parser.add_argument('--linear_features', nargs='+', help='Linear features in model',default=[])
parser.add_argument("--outdir", type=str, help="Where files should be written to")


args = parser.parse_args()

DATAPATH = args.data
MODEL_PATH = args.model
MAX_NAN_RATIO = args.max_nan_ratio
SEQ_COL = args.seq_col
FEATURES = args.linear_features
OUTDIR = args.outdir

# Example
# DATAPATH = "../../BigFiles/HEK293TTLLM_w_predictions.pkl"
# MODEL_PATH = "../../BigFiles/Results/TrainedModels/SeqStructHuman5BestFold.h5"
# MAX_NAN_RATIO = 0.6
# SEQ_COL = "first_100_cdsCOMB"
# FEATURES = []
# OUTDIR = "test"

COMB=False

if "COMB" in SEQ_COL:
    SEQ_COL=SEQ_COL.split("COMB")[0]
    COMB = True


print("Params...........................................................................")                    
print("Data: ",DATAPATH)
print("Model: ",MODEL_PATH)
print("Max nan ratio: ",MAX_NAN_RATIO)
print("Seq col: ",SEQ_COL)
print("Features in model: ",FEATURES)
print("Using full model: ",COMB)
print("Outdir: ",OUTDIR)
print(".................................................................................")

# Layer which slices input tensor into three tensors, one for each frame w.r.t. the canonical start
class FrameSliceLayer(Layer):
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        super().build(input_shape) 
    
    def call(self, x):
        shape = K.shape(x)
        x = K.reverse(x, axes=1) # reverse, so that frameness is related to fixed point (start codon)
        frame_1 = tf.gather(x, K.arange(start=0, stop=shape[1], step=3), axis=1)
        frame_2 = tf.gather(x, K.arange(start=1, stop=shape[1], step=3), axis=1)
        frame_3 = tf.gather(x, K.arange(start=2, stop=shape[1], step=3), axis=1)
        return [frame_1, frame_2, frame_3]
    
    def compute_output_shape(self, input_shape):
        if len(input_shape) == 2:
            return [(input_shape[0], None),(input_shape[0], None),(input_shape[0], None)]
        return [(input_shape[0], None, input_shape[2]),(input_shape[0], None, input_shape[2]),(input_shape[0], None, input_shape[2])]


def get_nan_ratio(struct):
    """
    Returns percentage of NaN values in list
    1 means all of them are NaN
    """
    count = 0
    for base in struct:
        if np.isnan(base):
            count+=1
    return count/len(struct)

def get_average_reactivity(signal):
    """
    Calculates the average for a list while ignoring nan values
    Returns 0.5 if there are only nan values
    """
    total = 0
    reactivity = 0

    for x in signal:
        if not np.isnan(x) and not x==-1.0:
            total +=1
            reactivity +=x
    if total == 0 and reactivity==0:
        return 0.5
    return reactivity/total

def encode_single_datapoint_for_seq_col(row,seq_col,encode_structure,linear_features=[],masking_window=None,
                           nuc_dict = {'a':[1.0,0.0,0.0,0.0],'c':[0.0,1.0,0.0,0.0],'g':[0.0,0.0,1.0,0.0], 
                            'u':[0.0,0.0,0.0,1.0], 't':[0.0,0.0,0.0,1.0], 
                            'n':[0.0,0.0,0.0,0.0]}):
    seq = row[seq_col]
    seq = seq.lower()
    #print(seq)
    one_hot = np.array([nuc_dict[x] for x in seq]).astype("float32") # get stacked on top of each other
    
    if encode_structure:
        structure_signal = row[seq_col+"_struct"].copy()
        #print(structure_signal)
        if masking_window!=None:
            for x in range(masking_window[0],masking_window[1]):
                structure_signal[x]=-1.0
                        
        struct = np.array([[-1.0] if np.isnan(x) else [x] for x in structure_signal]).astype("float32")
        one_hot = np.c_[struct,one_hot]
        
    # Add 3rd dimension to have it ready for prediction
    # one_hot = np.expand_dims(one_hot,axis=0)
        
    if linear_features!=[]:
        return [one_hot,np.expand_dims(np.array([row[f] for f in linear_features]).astype("float32"),axis=0)]
    
    return one_hot

def encode_single_datapoint(row,seq_col,encode_structure,linear_features=[],masking_window=None,using_full_model=False):
    if not using_full_model:
        return encode_single_datapoint_for_seq_col(row,seq_col,encode_structure,linear_features,masking_window)
    else:
        if seq_col=="utr":
            return [encode_single_datapoint_for_seq_col(row,"utr",encode_structure,linear_features,masking_window),
                   encode_single_datapoint_for_seq_col(row,"utr3",encode_structure,linear_features,None),
                   encode_single_datapoint_for_seq_col(row,"first_100_cds",encode_structure,linear_features,None)]
        if seq_col=="first_100_cds":
            return [encode_single_datapoint_for_seq_col(row,"utr",encode_structure,linear_features,None),
                   encode_single_datapoint_for_seq_col(row,"utr3",encode_structure,linear_features,None),
                   encode_single_datapoint_for_seq_col(row,"first_100_cds",encode_structure,linear_features,masking_window)]
        if seq_col=="utr3":
            return [encode_single_datapoint_for_seq_col(row,"utr",encode_structure,linear_features,None),
                   encode_single_datapoint_for_seq_col(row,"utr3",encode_structure,linear_features,masking_window),
                   encode_single_datapoint_for_seq_col(row,"first_100_cds",encode_structure,linear_features,None)]
        else:
            assert False, "Error. Invalid seq col"

def expand_dims_for_multi_input_single_datapoint(enc_datapoint):
    return [np.expand_dims(enc_datapoint[0],axis=0),
           np.expand_dims(enc_datapoint[1],axis=0),
           np.expand_dims(enc_datapoint[2],axis=0)]

def multi_input_list2batch(input_list):
    utr = []
    first_100_cds = []
    utr3 = []
    for x in input_list:
        utr.append(x[0])
        first_100_cds.append(x[1])
        utr3.append(x[2])
        
    return [np.array(utr),
           np.array(first_100_cds),
           np.array(utr3)]

def structure_occlusion(row,seq_col,model,window_size=5,nan_masking_value=1234,min_length=0,padding_value=np.nan,using_full_model=False,min_seq_len = 20):
    """
    Main method: Mask-based creation of structure attribution map
    """    
    predictions = []

    sequence = row[seq_col]
    structure = row[seq_col+"_struct"]

    try:
        if using_full_model:
            baseline_prediction = model.predict(expand_dims_for_multi_input_single_datapoint(encode_single_datapoint(row,seq_col,True,linear_features=FEATURES,using_full_model=using_full_model)))[0][0]
        else:
            baseline_prediction = model.predict(np.expand_dims(encode_single_datapoint(row,seq_col,True,linear_features=FEATURES,using_full_model=using_full_model),axis=0))[0][0]
    except Exception as e:
        print(e.message)
        print("Model prediction failed for seq: ",sequence)
        return None

    encoded_sequences = []
    indices_without_prediction = []
    
    for index in range(len(sequence)):
        window = sequence[index:index+window_size]
        # if we are at the end
        if len(window)<window_size:
            continue

        # We return a masking value if the window contains any nans
        if get_nan_ratio(structure[index:index+window_size])>0.0:
            # predictions.append(nan_masking_value)
            indices_without_prediction.append(index)
            continue

        enc_datapoint = encode_single_datapoint(row,seq_col,True,linear_features=FEATURES,masking_window=(index,index+window_size),using_full_model=using_full_model)
        encoded_sequences.append(enc_datapoint)

    # This should fail if there are no windows of 5 that don't contain nans
    if len(encoded_sequences)==0:
        return None

    batch_predictions = []
    # Create batch and get model prediction
    if using_full_model:
        data_batch = multi_input_list2batch(encoded_sequences)
    else:
        data_batch = np.stack(encoded_sequences, axis = 0)
    try: 
        batch_predictions = model.predict(data_batch).squeeze().tolist()
    except:
        print("Batch prediction failed...")
        return None
                    
    for index in range(len(sequence)):
        if index in indices_without_prediction:
            predictions.append(nan_masking_value)
        else:
            if type(batch_predictions)!=list:
                print("something with predictions is weird")
                print(batch_predictions)
                return None
            if len(batch_predictions)==0:
                break
            else:
                predictions.append(baseline_prediction - batch_predictions.pop(0))
        
    # We append last element x times to match sequence length
    padding_needed = len(sequence)-len(predictions)

    for _ in range(padding_needed):
        predictions+=[predictions[-1]]
        
    # Pad the signal in order to save them all in one batch later
    if min_length > 0:
        padding_needed = min_length - len(predictions)
        predictions = [padding_value for _ in range(padding_needed)] + predictions


    return predictions

print("Loading data and model...")

with open(DATAPATH,"rb") as f:
    data = pickle.load(f)

data = data.reset_index()

if not COMB:
    data[SEQ_COL+"_nan_ratio"] = data[SEQ_COL+"_struct"].apply(lambda x: get_nan_ratio(x))
    data[SEQ_COL+"_mean_react"] = data[SEQ_COL+"_struct"].apply(lambda x: get_average_reactivity(x))

    data=data[data[SEQ_COL+"_nan_ratio"]<=MAX_NAN_RATIO]
    data=data.reset_index()

model = load_model(MODEL_PATH,
                          custom_objects={'FrameSliceLayer': FrameSliceLayer})

print("Creating structure attribution maps...")

if not os.path.isdir(OUTDIR):
    os.mkdir(OUTDIR)

struct_attrib_maps = []
tested_genes = []

max_length = np.max([len(x) for x in data[SEQ_COL]])

for index,row in tqdm(data.iterrows(),total=len(data)):
    
    attmap = structure_occlusion(row=row.copy(),
                        seq_col=SEQ_COL,
                        window_size=5,
                        model=model,
                        nan_masking_value = 1234,
                        min_length = max_length,
                        padding_value = np.nan,
                        using_full_model=COMB)
    print(index)    
    if attmap is not None:
        tested_genes.append(data.iloc[index]["transcript_ID"])
        struct_attrib_maps.append(attmap)

print(np.array(struct_attrib_maps).shape)

print("Done, saving...")

np.save(OUTDIR+"/structure_attribs_masking.npy",np.array(struct_attrib_maps))

with open(OUTDIR+"/tested_genes.txt","w") as f:
    for x in tested_genes:
        f.write(x+"\n")

print("All done")
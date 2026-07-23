import re
import random
import os
import pickle
import itertools
import functools
import operator


import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.utils import shuffle
import tensorflow as tf
from tensorflow.keras.utils import Sequence

# seeds
random.seed(1234)
np.random.seed(1234)




###################################################################################################
############# Important functions for model training and optimizing ###############################
###################################################################################################



#################################################
##### Data encoding and batch loading ###########
#################################################
# Code adapted from https://github.com/Karollus/5UTR

def train_test_split(df, val_percentage = 0.2, include_test_set=False, test_percentage = 0.1):
    """
    Input: Data frame
    Output: Random fractions of the dataframe - train, validation and test set
    """
    df_shuffled = shuffle(df)
    if include_test_set:
        print("Make test set...")
        # We take 10% away from the entire df as test set before doing 80/20 split
        test_set_size = int(data_dict.shape[0]*test_percentage)
        df_shuffled = df_shuffled[test_set_size:]
        test_set = df_shuffled[:test_set_size]
    # train val split
    val_set_size = int(df.shape[0]*val_percentage)
    train_set = df_shuffled[val_set_size:]
    val_set = df_shuffled[:val_set_size]
    if include_test_set:
        return train_set,val_set_test_set
    else:
        return train_set,val_set



class EncodingFunction:

    def __init__(self, name):
        self.name = name
    
    def __call__(self, df):
        pass

    
class DataFrameExtractor(EncodingFunction):
    """
    Extracts the y-value from a pandas data frame
    """
    
    def __init__(self, col, method="stack"):
        self.col = col
        super().__init__(col)
        self.method = method
        
    def __call__(self, df):
        if self.method == "direct":
            return np.array(df[self.col])
        elif self.method == "stack":
            return np.stack(df[self.col], axis = 0)
        elif self.method == "pad_stack":
            max_len = len(max(df[self.col], key=len))
            col_list = []
            for vector in df[self.col]:
                if len(vector) < max_len:
                    vector = np.concatenate([np.zeros(max_len - len(vector)), vector])
                col_list.append(vector)
            return np.stack(col_list, axis = 0)
        else:
            return np.concatenate(list(df[self.col]), axis = 0)


def encode_single_value(value, filter_size=128):
    """
    We need this to create a tensor which fits the filter size of the convolutions in order to concat
    this to the fully-connected layers later
    """
    return [float(value) for _ in range(0,filter_size)]



def nan_test(array):
    """
    Just checks if the array contains nan values
    """
    if True in np.isnan(array):
        print("Warning!. Vector contains nan values!")
        print(array)

class OneHotEncoder(EncodingFunction):
    
    """ 
    Input: Sequences such as "aGUGGAdA"
    Output: The same sequences in a one hot encoding (padded with Ns to make it have a certain length)
    """

    def __init__(self,utr5=True,utr3=False,utr3andcds=False,utr5_struct=False,utr3_struct=False,
                 cds=False,cds_struct=False,m6A=False,utr5_input_size=4,utr3_input_size=4,min_len=None,zero_padding=True,truncate=False,
                 cross_attention_experiment=False,pad_post=False,m6A_signal=False,entire_cds=False,right_pad_utr3=False,linear_features=[]):
        
        self.utr5=utr5
        self.utr3=utr3
        self.utr3andcds=utr3andcds
        self.cds=cds
        self.utr5_struct=utr5_struct
        self.utr3_struct=utr3_struct
        self.cds_struct=cds_struct
        self.m6A=m6A
        self.utr5_input_size=utr5_input_size
        self.utr3_input_size=utr3_input_size
        self.min_len=min_len
        self.zero_padding=zero_padding
        self.truncate=truncate
        # Both UTRs get truncated and 5'UTRs get zero padded in the back
        self.cross_attention_experiment=cross_attention_experiment
        self.pad_post = pad_post
        self.m6A_signal = m6A_signal
        self.entire_cds = entire_cds
        self.right_pad_utr3=right_pad_utr3
        self.linear_features=linear_features

        print("Zero padding: ",self.zero_padding)

        if self.zero_padding:
            self.nuc_dict = {'a':[1.0,0.0,0.0,0.0],'c':[0.0,1.0,0.0,0.0],'g':[0.0,0.0,1.0,0.0], 
                            'u':[0.0,0.0,0.0,1.0], 't':[0.0,0.0,0.0,1.0], 
                            'n':[0.0,0.0,0.0,0.0]}
            
        else:
            self.nuc_dict = {'a':[1.0,0.0,0.0,0.0],'c':[0.0,1.0,0.0,0.0],'g':[0.0,0.0,1.0,0.0], 
                         'u':[0.0,0.0,0.0,1.0], 't':[0.0,0.0,0.0,1.0], 
                         'n':[-2.0,-2.0,-2.0,-2.0]}

        self.struct_dict = {'h':[1.0,0.0,0.0,0.0,0.0,0.0],'s':[0.0,1.0,0.0,0.0,0.0,0.0],'i':[0.0,0.0,1.0,0.0,0.0,0.0], 
                         'm':[0.0,0.0,0.0,1.0,0.0,0.0], 'f':[0.0,0.0,0.0,0.0,1.0,0.0], 
                         't':[0.0,0.0,0.0,0.0,0.0,1.0], 'p':[0.0,0.0,0.0,0.0,0.0,0.0]}
        #super().__init__(col)
        
    def encode_predicted_structure(self,seq,max_len):
        pad = "P"
        length = len(seq)
        if max_len > 0 and self.min_len is None:
            padding_needed = max_len - length
            seq = "".join([pad for _ in range(padding_needed)]) + seq
        if self.min_len is not None:
            if len(seq) < self.min_len:
                seq = "".join([pad for _ in range((self.min_len - len(seq)))]) + seq
            if len(seq) > self.min_len:
                seq = seq[(len(seq) - self.min_len):]
        seq = seq.lower()
        return np.array([self.struct_dict[x] for x in seq]).astype("float32")

        
    def encode_icshape(self, seq,max_len,col,pad = -2.0):
        # We use -2 for padding and -1 for nan values
        length = len(seq)
        
        if max_len > 0 and self.min_len is None:
            padding_needed = max_len - length
            # pad the other side if needed
            if (self.cross_attention_experiment and col=="utr") or self.pad_post:
                seq = seq+[pad for _ in range(padding_needed)]
            else:
                seq = [pad for _ in range(padding_needed)] + seq
        if self.min_len is not None:
            assert False, "This code is needed"
            if len(seq) < self.min_len:
                seq = [pad for _ in range((self.min_len - len(seq)))] + seq
            if len(seq) > self.min_len:
                seq = seq[(len(seq) - self.min_len):]
        
        # we swap nans with -1
        one_hot = np.array([[-1.0] if np.isnan(x) else [x] for x in seq]).astype("float32")

        nan_test(one_hot)
        
        if self.cross_attention_experiment:
            # tail of 3'UTR, head of 5'UTR
            if col=="utr3":
                one_hot = one_hot[-200:]
            else:
                one_hot = one_hot[:200]
        
        return one_hot
    
    def encode_structures(self,df,col):
        max_len = max(len(max(df[col], key=len)),len(max(df[col], key=len)))
        struct = np.stack([self.encode_icshape(seq, max_len,col) 
                         for seq in df[col]],axis = 0)
        return struct
        
    def encode_seq(self, seq,max_len=0,col="utr"):
        length = len(seq)
        if max_len > 0 and self.min_len is None:
            padding_needed = max_len - length
            if self.cross_attention_experiment and col=="utr":
                seq = seq + "N"*padding_needed
            elif self.right_pad_utr3 and col=="utr3":
                seq = seq + "N"*padding_needed

            else:
                seq = "N"*padding_needed + seq
        if self.min_len is not None:
            assert False, "This code is needed"
            if len(seq) < self.min_len:
                seq = "N"*(self.min_len - len(seq)) + seq
            if len(seq) > self.min_len:
                seq = seq[(len(seq) - self.min_len):]
        seq = seq.lower()
        one_hot = np.array([self.nuc_dict[x] for x in seq]).astype("float32") # get stacked on top of each other

        nan_test(one_hot)

        # For Optimus5Prime, we have to trucate to 100nts
        if self.truncate:
            one_hot = one_hot[-100:]
            
        if self.cross_attention_experiment:
            # tail of 3'UTR, head of 5'UTR
            if col=="utr3":
                one_hot = one_hot[-200:]
            else:
                one_hot = one_hot[:200]
                
        return one_hot
    
    
    def encode_sequences(self,df,col):
        max_len = max(len(max(df[col], key=len)),len(max(df[col], key=len)))
        sequences = np.stack([self.encode_seq(seq=seq, max_len=max_len,col=col) 
                         for seq in df[col]], axis = 0)
        
        # Do we want to add icSHAPE?
        if (col=="utr" and self.utr5_input_size>4) or (col=="utr3" and self.utr3_input_size>4) or (col=="first_100_cds" and self.utr5_input_size>4):
            struct = np.stack([self.encode_icshape(seq, max_len,col) 
                        for seq in df[col+"_struct"]],axis = 0)

            sequences = np.c_[struct,sequences]
            
        # Do we want to add m6A signal?
        if self.m6A_signal:
            m6A_sig = np.stack([self.encode_icshape(seq, max_len,col, pad=-1) 
                        for seq in df[col+"_binary_m6A_signal"]],axis = 0)

            sequences = np.c_[m6A_sig,sequences]
                
        return sequences
    
    
    def __call__(self, df):
        inputs = []

        # Sequence features
        if self.utr5:
            inputs.append(self.encode_sequences(df,"utr"))
        if self.utr3:
            inputs.append(self.encode_sequences(df,"utr3"))
        if self.utr3andcds:
            inputs.append(self.encode_sequences(df,"utr3andcds"))
        if self.cds:
            inputs.append(self.encode_sequences(df,"first_100_cds"))
        if self.entire_cds:
            inputs.append(self.encode_sequences(df,"cds"))
            
        # Structure features
        if self.utr5_struct:
            inputs.append(self.encode_structures(df,"utr_struct"))
        if self.utr3_struct:
            inputs.append(self.encode_structures(df,"utr3_struct"))   
        
        # m6A
        if self.m6A:
            m6A_scores = np.stack([seq for seq in df["m6A_cds_norm"]], axis = 0)
            inputs.append(m6A_scores)

        # Encode linear features if there are any
        if self.linear_features!=[]:
            lin_feat_encodings = []
            for _,row in df.iterrows():
                lin_feat_encodings.append([row[x] for x in self.linear_features])
            lin_feat_encodings=np.array(lin_feat_encodings)
            inputs.append(lin_feat_encodings)
            
        return inputs        
        
        

class DataSequence(Sequence):
    
    def __init__(self, df,
                 encoding_functions=[],
                 input_order=None,
                 output_encoding_fn=None,
                 batch_size=128, shuffle=True):
        self.df = df.copy()
        self.df = df.reset_index(drop=True)
        self.encoding_functions = encoding_functions.copy()
        self.output_encoding_fn = output_encoding_fn
        self.indices = np.arange(len(self.df))
        self.batch_size = batch_size
        if input_order is not None:
            fn_dict = {fn.name:fn for fn in self.encoding_functions}
            self.encoding_functions = [fn_dict[name] for name in input_order]
        self.shuffle = shuffle
        super().__init__()

    def __len__(self):
        return int(np.ceil(len(self.df) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_df = self.df.iloc[self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]]
        # Feed input
        inputs = [fn(batch_df) for fn in self.encoding_functions]
        if self.output_encoding_fn is None:
            return inputs
        else:
            return (inputs, self.output_encoding_fn(batch_df))
            
    def on_epoch_end(self):
        'Updates indices after each epoch'
        self.indices = np.arange(len(self.df))
        if self.shuffle:
            np.random.shuffle(self.indices)


            
            
##########################################################
######## Evaluation ######################################
##########################################################


            
def test_model(model, x_val,y_val):
    """
    calculates pearson CC for given model and
    validation set
    """
    ytrue = y_val
    yhat = model.predict(x_val[0])
    return stats.pearsonr(yhat.reshape(-1), y_val)            
            
            

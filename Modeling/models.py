import keras
from keras.layers import Input, Dense, Conv1D, GlobalMaxPooling1D, GlobalAveragePooling1D, Dropout, Concatenate, Lambda, Flatten, ZeroPadding1D, MaxPooling1D, BatchNormalization, ThresholdedReLU, Masking, Add, LSTM, SpatialDropout1D, GRU, Bidirectional,MaxPool1D
from keras.models import Model
from keras.layers import Layer
from keras import losses
from keras import backend as K
import tensorflow as tf
import numpy as np
from keras.layers import MultiHeadAttention


# seeds

np.random.seed(1234)


####################################################################################################
############### Framepool Model (code taken from https://github.com/Karollus/5UTR) #################
####################################################################################################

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
    
# Masking to prevent zero padding to influence results
def compute_pad_mask(x):
    return K.sum(x, axis=2)

def apply_pad_mask(input_tensors):
    tensor = input_tensors[0]
    mask = input_tensors[1]
    mask = K.expand_dims(mask, axis=2)
    # have to change to tf.multiply because of version
    return tf.multiply(tensor, mask)

# Average pooling that accounts for masking
def global_avg_pool_masked(input_tensors):
    tensor = input_tensors[0]
    mask = input_tensors[1]
    mask = K.expand_dims(mask, axis=2)
    return K.sum(tensor, axis=1)/K.sum(mask, axis=1)

def convolve_and_mask(conv_features, pad_mask, n_filters, kernel_size, suffix, prefix="",
                      padding="causal", dilation=1, batchnorm=False, conv_dropout=0.0):
    convolution = Conv1D(filters=n_filters, kernel_size=kernel_size, dilation_rate=dilation, activation='relu', 
                           padding=padding, name=prefix+"convolution_"+suffix)
    conv_features = convolution(conv_features)
    conv_features = Lambda(apply_pad_mask, name=prefix+"apply_pad_mask_"+suffix)([conv_features, pad_mask]) # Mask padding
    if batchnorm:
        conv_features = BatchNormalization(axis=2, name="batchnorm_"+suffix)(conv_features)
    if conv_dropout > 0.0:
        conv_features = SpatialDropout1D(dropout, name=prefix+"1d_dropout_"+suffix)(conv_features)
    return conv_features

def inception_block(conv_features, pad_mask, n_filters, suffix, prefix=""):
    conv_features_3 = convolve_and_mask(conv_features, pad_mask, n_filters[0], kernel_size=3, suffix="incept3_"+suffix, prefix=prefix)
    conv_features_5 = convolve_and_mask(conv_features, pad_mask, n_filters[1], kernel_size=5, suffix="incept5_"+suffix, prefix=prefix)
    conv_features_7 = convolve_and_mask(conv_features, pad_mask, n_filters[2], kernel_size=7, suffix="incept7_"+suffix, prefix=prefix)
    conv_features = Concatenate(name="incept_concat"+suffix)([conv_features_3, conv_features_5, conv_features_7])
    return conv_features

def create_frame_slice_model(n_conv_layers=3, 
                        kernel_size=[8,8,8], n_filters=128, dilations=[1, 1, 1],
                        padding="causal", use_batchnorm=False,
                        conv_dropout=[0.0, 0.0, 0.0],
                        use_inception=False, skip_connections="", 
                        n_dense_layers=1, fc_neurons=[64], fc_drop_rate=0.2,
                        only_max_pool=False,
                        loss='mean_squared_error',
                        use_counter_input=False,
                        use_scaling_regression=False, library_size=6,
                        input_size = 4):
    # Inputs
    input_seq = Input(shape=(None, input_size), name="input_seq")
    inputs = input_seq
    conv_features = input_seq
    # Compute presence of zero padding
    pad_mask = Lambda(compute_pad_mask, name="compute_pad_mask")(conv_features)
    # Hasan-track
    if use_counter_input:
        input_counter = Input(shape=(None, ), name="input_counter")
        inputs = [input_seq, input_counter]
        counter = Lambda(lambda x: K.expand_dims(x, axis=2), name="dim_expand")(input_counter)
        conv_features = Concatenate(axis=-1, name="concat_counter")([conv_features, counter])
    # Convolution
    layer_list = []
    for i in range(n_conv_layers):
        if skip_connections:
            conv_features_shortcut = conv_features #shortcut connections
        if use_inception:
            conv_features = inception_block(conv_features, pad_mask, n_filters, suffix=str(i))   
        else:
            conv_features = convolve_and_mask(conv_features, pad_mask, n_filters, kernel_size[i], 
                                                          suffix=str(i), padding=padding, 
                                                          dilation=dilations[i], 
                                                          batchnorm=use_batchnorm,
                                                          conv_dropout=conv_dropout[i])   
        if skip_connections == "residual" and i > 0:
            conv_features = Add(name="add_residual_"+str(i))([conv_features, conv_features_shortcut])
        elif skip_connections == "dense":
            conv_features = Concatenate(axis=-1, name="concat_dense_"+str(i))([conv_features,
                                                                               conv_features_shortcut])
    # Frame based masking    
    frame_masked_features = FrameSliceLayer(name="frame_masking")(conv_features)
    frame_masked_pad_mask = FrameSliceLayer(name="frame_masking_padmask")(pad_mask)
    # Pooling
    pooled_features = []
    max_pooling = GlobalMaxPooling1D(name="pool_max_frame_conv")
    avg_pooling = Lambda(global_avg_pool_masked, name="pool_avg_frame_conv")
    pooled_features = pooled_features + \
                    [max_pooling(frame_masked_features[i]) for i in range(len(frame_masked_features))]
    if not only_max_pool:
        pooled_features = pooled_features + [avg_pooling([frame_masked_features[i], frame_masked_pad_mask[i]]) for i in 
                     range(len(frame_masked_features))]
    pooled_features = Concatenate(axis=-1, name="concatenate_pooled")(pooled_features)
    # Add tis_context if necessary
    concat_features = pooled_features
    # Prediction (Dense layer)
    predict = concat_features
    for i in range(n_dense_layers):
        predict = Dense(fc_neurons[i], activation='relu', name="fully_connected_"+str(i))(predict)
        predict = Dropout(rate=fc_drop_rate, name="fc_dropout_"+str(i))(predict)
    predict = Dense(1, name="mrl_output_unscaled")(predict) 
    # Scaling regression
    if use_scaling_regression:
        input_experiment = Input(shape=(library_size, ), name="input_experiment")
        predict = Lambda(interaction_term, name="interaction_term")([predict, input_experiment])
        predict = Concatenate(axis = 1, name="prepare_regression")([predict, input_experiment])
        predict = Dense(1, name="scaling_regression", use_bias=False)(predict)
        inputs = [inputs] + [input_experiment]
    """ Model """
    model = Model(inputs=inputs, outputs=predict)
    adam = tf.keras.optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-08)
    model.compile(loss=loss, optimizer=adam)
    return model

class Scooter():
    def __init__(self, utr5_input_size=4,utr3_input_size=4, utr5=False,utr3=False,utr3andcds=False,utr5_struct=False,utr3_struct=False,
                 cds=False,cds_struct=False,m6A=False,skip_connections=None,linear_features=None,entire_cds=False):
        self.utr5_input_size = utr5_input_size
        self.utr3_input_size = utr3_input_size
        self.utr5=utr5
        self.utr3=utr3
        self.utr3andcds=utr3andcds
        self.cds=cds
        self.utr5_struct=utr5_struct
        self.utr3_struct=utr3_struct
        self.cds_struct=cds_struct
        self.m6A=m6A
        self.linear_features=linear_features
        self.skip_connections=skip_connections
        self.entire_cds=entire_cds

        
    def create_sequence_branch(self,name):

        attention = False
        
        if name =="3UTR" or name=="3UTRandCDS":
            inputseq = Input(shape=(None, self.utr3_input_size), name=name)
            num_conv_layers=3
            num_conv_filters=64
            kernel_size = 5
            conv_dropout_rate = 0.2
            global_pool = "rnnmaxpool"
    
        elif name=="5UTR" or name=="CDS":
            inputseq = Input(shape=(None, self.utr5_input_size), name=name)
            num_conv_layers=3
            num_conv_filters=64
            kernel_size = 5
            conv_dropout_rate = 0.2
            global_pool = "fp"

        for i in range(num_conv_layers):
            
            if self.skip_connections:
                conv_features_shortcut=(inputseq if i==0 else conv)
            # We use valid padding if we use maxpool to make sure they, indeed, reduce the feature vector
            conv = Conv1D(filters=num_conv_filters,kernel_size=kernel_size, activation="relu", padding="same" if "maxpool" not in global_pool else "valid")(inputseq if i==0 else conv)
            if "maxpool" in global_pool and not self.skip_connections:
                conv = MaxPool1D(pool_size=2,strides=2)(conv)
                conv = Dropout(conv_dropout_rate)(conv)
            else:
                conv = SpatialDropout1D(conv_dropout_rate)(conv)
            
            if self.skip_connections == "residual" and i > 0:
                conv = Add()([conv, conv_features_shortcut])
            elif self.skip_connections == "dense":
                conv = Concatenate(axis=-1)([conv,conv_features_shortcut])
            

        if global_pool=="fp":
            # Frame based masking    
            frame_masked_features = FrameSliceLayer()(conv)
            # Pooling
            pooled_features = []
            max_pooling = GlobalMaxPooling1D()
            avg_pooling = GlobalAveragePooling1D()
            pooled_features = pooled_features + \
                            [max_pooling(frame_masked_features[i]) for i in range(len(frame_masked_features))]
            pooled_features = pooled_features + [avg_pooling(frame_masked_features[i]) for i in 
                            range(len(frame_masked_features))]
            pooled_features = Concatenate(axis=-1)(pooled_features)

        elif global_pool=="avgandmax":
            print("Global max and average pooling")
            pooled_features = Concatenate()([GlobalMaxPooling1D()(conv),GlobalAveragePooling1D()(conv)])

        elif "rnn" in global_pool:
            #adding attention to RNN
            if attention:
                pooled_features = Bidirectional(GRU(64,return_sequences=True))(conv)
                pooled_features = BahdanauAttention()(pooled_features)
            else:
                pooled_features = Bidirectional(GRU(64,return_sequences=False))(conv)
            
        elif "gap" in global_pool:
            pooled_features = GlobalAveragePooling1D()(conv)
        elif "flatten" in global_pool:
            pooled_features = Flatten()(conv)
        else:
            pooled_features = conv
                    
        return inputseq, pooled_features
        
    def build(self):
        """
        We have a defined output head and concatenate different branches to it
        """
        #one more as experiment for val loss decreasing but train loss not
        no_dense_layers = 1
        dropout_rate = 0.2
        no_neurons = 32
  
        
        
        inputs = []
        branches = []
        
        if self.utr5:
            inp,branch=self.create_sequence_branch("5UTR")
            inputs.append(inp)
            branches.append(branch)
            
        if self.utr3:
            inp,branch=self.create_sequence_branch("3UTR")
            inputs.append(inp)
            branches.append(branch)
            
        if self.utr3andcds:
            inp,branch=self.create_sequence_branch("3UTRandCDS")
            inputs.append(inp)
            branches.append(branch)

        if self.cds:
            inp,branch=self.create_sequence_branch("CDS")
            inputs.append(inp)
            branches.append(branch)

        if self.entire_cds:
            inp,branch=self.create_sequence_branch("CDS")
            inputs.append(inp)
            branches.append(branch)

        if self.utr5_struct:
            inp,branch=self.create_structure_branch("5UTRstruct")
            inputs.append(inp)
            branches.append(branch)
            
        if self.utr3_struct:
            inp,branch=self.create_structure_branch("3UTRstruct")
            inputs.append(inp)
            branches.append(branch)
            
        if self.cds_struct:
            inp,branch=self.create_structure_branch("CDSstruct")
            inputs.append(inp)
            branches.append(branch)

        if self.m6A:
            inp,branch=self.create_structure_branch("m6A")
            inputs.append(inp)
            branches.append(branch)
            
        if self.linear_features is not None:
            inp = Input(shape=(self.linear_features),dtype='float32')
            branch = Dropout(0.0)(inp)
            inputs.append(inp)
            branches.append(branch)
        
        predict = branches[0]
        
        if len(branches)>1:
            for branch in branches:
                predict = Concatenate()([predict,branch])
        
        for _ in range(no_dense_layers-1):
            predict = Dense(no_neurons, activation="relu")(predict)
            predict = Dropout(dropout_rate)(predict)
        
        # for polyseq: no bias initialization, and higher learning rate
        output = Dense(1,activation="linear")(predict)
            
        model = tf.keras.Model(inputs=inputs, outputs=output, name="ScUTR")

        adam = tf.keras.optimizers.Adam(learning_rate=0.00001)

        model.compile(loss='mean_squared_error', optimizer=adam, metrics=['mean_absolute_error'])

        return model    

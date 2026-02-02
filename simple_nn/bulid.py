from tensorflow.keras.models import Sequential # type:ignore
from tensorflow.keras.layers import Dense, Input # type:ignore
import tensorflow as tf
from typing import Any


def meta_data(load_data : bool = False):
        r'''
        # *this module is creates a SeQuential NeuralNetwork in `N` number of layer and units all packed in lists input to return a standard fully connected  NeuralNetwork*
        '''
        pass
    
def SeQ( 
                    model_name = "simplenn" , 
                    model_input_shape : tuple = (1 , 1) ,
                    model_layers_types : Any = 'Dense',
                    model_all_one_layer : str = 'Dense',
                    range_of_layers : int  = 3 , 
                    Numberofunits_in_each_layer : list  = [3, 5, 1] , 
                    activation : list = ['relu',...] ,
                    front_layer = 'Flatten',
                    front_layer_name = "_",
                    layer_names = [],
                    hparm_lists_indexs_equal : bool = False):# -> Any:

     r'''
     SeQ(Sequential Model Builder) :
     ============
     **use of this function it creates Sequential Neural Network model that based on our need :**

     -> *advantage is Large Range of Thin-Dense layers creates.by defaulty also, is capible of override by any layer in tensorflow.keras.layers*

     -> *infront we give the input_shape and front layer. and (1 x 1) Scalers and the front_layer is Flatten layer by defaultly.*

     -> *we able to give list of homogenous(same) [or] non-homogenous(not-same) activation function. in defaultly relu activation*

     -> *we pass of number of layers, and all are Dense-Thin layers only and units of each layer needs and is operated in relu activation by defaultly.*

     -> *we pass model name in without any white space in between the name letters and words*

     -> * also continous at one layer baseb by giving 

     # -------------------------------------------

     >>> simple_nn().simple_model()
     >>> simple_model(
                    model_name = "SimpleNeuralNetwork", 
                    range_of_layers = 3, 
                    Numberofunits_in_each_layer = [3, 5, 1]
                    activation = ['relu','relu','softmax']) # any activation. but, it must range of layers

     # --------------------------------------------

     # *hyper-parameter* :
     =====================

               If you passing a different list of layers and names and types and activations.
               You must same length of all lists of parametric arguments passing...
               
     #---------------------------------------------

     >>> number of layers are = [1 , 2 , 3] | []
     >>> #if pass layer types
     >>> layer types = [Dense, Conv2d, Conv3d] | []

     #---------------------------------------------

     *****finally : you must know that all layers have same parameter passed. either you dont given [or] given. You Must give hparm_list_indexs_equal as True if all parameter which lists you given are equal index value.*****
     '''
     if hparm_lists_indexs_equal : 
               #if empty list the loop rasies index out of bounds errors           
               if layer_names == []:
                    layer_names = ['' for _ in range(range_of_layers)]
               
               #because the model in list typehint
               if model_layers_types != 'Dense':
                    #because the layers[0] as Flatten [or] something else
                    if model_layers_types[0] == 'Flatten':
                         #so, keep it Dense Layer
                         model_layers_types[0] = 'Dense'

                    model_layers_types = [getattr(tf.keras.layers , model_layers_types[_])  for _ in range(range_of_layers)] # type:ignore
                    layers = [model_layers_types[_](units = Numberofunits_in_each_layer[_] , activation = str(activation[_]) , name  = str(_) + '_' + layer_names[_]) for _ in range(range_of_layers)]

               elif model_layers_types == 'Dense':
                    layers = [Dense(units = Numberofunits_in_each_layer[_] , activation = str(activation[_]) , name  = str(_) + '_' + layer_names[_]) for _ in range(range_of_layers)]

               else :
                    if model_all_one_layer != 'Dense':
                         all_one_layer = getattr(tf.keras.layers, model_all_one_layer)
                         layers = [all_one_layer(units = Numberofunits_in_each_layer[_] , activation = str(activation[_]) , name  = str(_) + '_' + layer_names[_]) for _ in range(range_of_layers)]

               if front_layer_name == '_':
                    front_layer_name = ''

               if isinstance(front_layer, str) :
                    layer = getattr(tf.keras.layers, front_layer)  #type:ignore
                    layers[0] = layer(name = front_layer_name , input_shape = model_input_shape)
               else :
                    layers[0] = Input(name = front_layer_name , shape = (model_input_shape))

               model = Sequential(name = model_name,
                                   layers = layers,
                                   trainable = True)
               
               model.summary(show_trainable = True)
     else :
          return Sequential()

     return model
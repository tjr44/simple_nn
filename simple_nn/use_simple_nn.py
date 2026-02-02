from simple_nn.bulid import SeQ

model = SeQ(
                model_name = "SimpleNeuralNetwork", 
                range_of_layers = 5,
                model_layers_types = [ 'Flatten' , 'Dense' , 'Dense' , 'Dense' , "Dense" ],
                model_input_shape = (24 , 24),
                layer_names = ['firstlayer', "second_layer", 'third_layer' , "forth_layer", 'fifth_layer'], 
                Numberofunits_in_each_layer = [3, 5, 10, 5, 3],
                activation = ['relu','relu','relu', 'relu', 'sigmoid'], # any activation. but, it must range of layers
                hparm_lists_indexs_equal = True
)
model.compile(
    optimizer = 'adam',
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)

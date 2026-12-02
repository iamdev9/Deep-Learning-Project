import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
from tensorflow.keras.preprocessing.image import img_to_array, load_img

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    
    base_model = model.layers[0]
    classifier_layers = model.layers[1:]

    last_conv_layer = base_model.get_layer(last_conv_layer_name) 
    last_pool_layer = base_model.get_layer('block5_pool')        

    base_grad_model = tf.keras.Model(
        base_model.inputs, 
        [last_conv_layer.output, last_pool_layer.output]
    )

    classifier_input = tf.keras.Input(shape=last_pool_layer.output.shape[1:])
    x = classifier_input
    for layer in classifier_layers:
        x = layer(x)
    classifier_model = tf.keras.Model(classifier_input, x)

    with tf.GradientTape() as tape:

        conv_output, pool_output = base_grad_model(img_array)

        tape.watch(conv_output)

        preds = classifier_model(pool_output)
        
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_and_display_gradcam(img_path, heatmap, cam_path="cam.jpg", alpha=0.4):
    img = load_img(img_path)
    img = img_to_array(img)

    heatmap = np.uint8(255 * heatmap)

    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
    superimposed_img.save(cam_path)
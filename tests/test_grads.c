#include "test_grads.h"
#include "../src/layer.h"
#include "../src/loss_activations.h"
#include "../src/matrix.h"
#include "../src/xor.h"
#include "test_helpers.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

Counts test_grads(void) {
    int counter = 0;
    int fail_counter = 0;

    Matrix Weights = mat_init(2, 1);
    const float fill_weights[] = {0.5f, -0.3f};
    fill_mat_from_arr(&Weights, fill_weights, sizeof(fill_weights) / sizeof(fill_weights[0]));

    Matrix Input = mat_init(4, 2);
    const float fill_input[] = {0, 0, 0, 1, 1, 0, 1, 1};
    fill_mat_from_arr(&Input, fill_input, sizeof(fill_input) / sizeof(fill_input[0]));

    Matrix Bias = mat_init(1, 1);
    const float fill_bias[] = {0.8f};
    fill_mat_from_arr(&Bias, fill_bias, sizeof(fill_bias) / sizeof(fill_bias[0]));

    Matrix Truth = mat_init(4, 1);
    const float fill_truth[] = {0, 0, 0, 1};
    fill_mat_from_arr(&Truth, fill_truth, sizeof(fill_truth) / sizeof(fill_truth[0]));

    // Forward Pass
    Matrix Probs = mat_init(4, 1);
    forward_pass(&Probs, &Input, &Weights, &Bias);
    float loss = mean_bce(&Truth, &Probs);
    printf("Loss after forward pass: %g\n", loss);
    // Backward Pass
    Matrix dW = mat_init(2, 1);
    Matrix dB = mat_init(1, 1);
    backward_pass(&dW, &dB, &Input, &Weights, &Probs, &Truth);

    // Calculate symmetric difference quotient for small h and compare to
    // backward_pass calculated gradients
    const float h = 1e-3f;
    const float threshold = 1e-2f;
    const float add_den = 1e-8f;
    for (int i = 0; i < Weights.rows; i++) {
        for (int j = 0; j < Weights.cols; j++) {
            counter++;
            float saved_weight = Weights.mat[i * Weights.cols + j];
            Weights.mat[i * Weights.cols + j] += h;
            forward_pass(&Probs, &Input, &Weights, &Bias);
            float loss_plus_h = mean_bce(&Truth, &Probs);
            Weights.mat[i * Weights.cols + j] = saved_weight;
            Weights.mat[i * Weights.cols + j] -= h;
            forward_pass(&Probs, &Input, &Weights, &Bias);
            float loss_minus_h = mean_bce(&Truth, &Probs);
            Weights.mat[i * Weights.cols + j] = saved_weight;

            float symmetric_grad = (loss_plus_h - loss_minus_h) / (2 * h);
            float relative_error =
                fabsf(symmetric_grad - dW.mat[i * dW.cols + j]) /
                (fmaxf(fabsf(symmetric_grad), fabsf(dW.mat[i * dW.cols + j])) + add_den);
            if (relative_error < threshold) {
                printf("PASS Relative gradient error (%g) is within tolerance for weight at row "
                       "%d, col %d\n",
                       relative_error, i, j);
            } else {
                fail_counter++;
                printf("FAIL Relative gradient error (%g) is greater than tolerance for weight "
                       "at row %d, col %d\n",
                       relative_error, i, j);
            }
        }
    }
    for (int i = 0; i < Bias.rows; i++) {
        for (int j = 0; j < Bias.cols; j++) {
            counter++;
            float saved_bias = Bias.mat[i * Bias.cols + j];
            Bias.mat[i * Bias.cols + j] += h;
            forward_pass(&Probs, &Input, &Weights, &Bias);
            float loss_plus_h = mean_bce(&Truth, &Probs);
            Bias.mat[i * Bias.cols + j] = saved_bias;
            Bias.mat[i * Bias.cols + j] -= h;
            forward_pass(&Probs, &Input, &Weights, &Bias);
            float loss_minus_h = mean_bce(&Truth, &Probs);
            Bias.mat[i * Bias.cols + j] = saved_bias;

            float symmetric_grad = (loss_plus_h - loss_minus_h) / (2 * h);
            float relative_error =
                fabsf(symmetric_grad - dB.mat[i * dB.cols + j]) /
                (fmaxf(fabsf(symmetric_grad), fabsf(dB.mat[i * dB.cols + j])) + add_den);
            if (relative_error < threshold) {
                printf("PASS Relative gradient error (%g) is within tolerance for bias at row "
                       "%d, col %d\n",
                       relative_error, i, j);
            } else {
                fail_counter++;
                printf("FAIL Relative gradient error (%g) is greater than tolerance for bias at "
                       "row %d, col %d\n",
                       relative_error, i, j);
            }
        }
    }

    mat_free(&Weights);
    mat_free(&Input);
    mat_free(&Bias);
    mat_free(&Truth);
    mat_free(&Probs);
    mat_free(&dW);
    mat_free(&dB);

    printf("%d tests, %d failed\n", counter, fail_counter);
    Counts counts = {.counter = counter, .fail_counter = fail_counter};
    return counts;
}

Counts test_xor_grads(Network *network) {
    const float input_vals[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const float truth_vals[] = {0, 1, 1, 0};
    Matrix input = mat_from_arr(4, 2, input_vals, ARRAY_LEN(input_vals));
    Matrix truth = mat_from_arr(4, 1, truth_vals, ARRAY_LEN(truth_vals));
    Layer *layers[] = {&network->layer1, &network->layer2};

    const float h = 1e-3f;
    const float threshold = 1e-2f;
    const float add_den = 1e-8f;
    int counter = 0;
    int fail_counter = 0;
    for (size_t layer_ind = 0; layer_ind < ARRAY_LEN(layers); layer_ind++) {
        Layer *current_layer = layers[layer_ind];
        for (int i = 0; i < current_layer->W.rows; i++) {
            for (int j = 0; j < current_layer->W.cols; j++) {
                counter++;
                xor_forward(network, &input, &truth);
                xor_backward(network, &input, &truth);
                float weight_gradient = current_layer->dW.mat[j + i * current_layer->dW.cols];

                float original_weight = current_layer->W.mat[j + i * current_layer->W.cols];
                current_layer->W.mat[j + i * current_layer->W.cols] += h;
                float forward_nudge_loss = xor_forward(network, &input, &truth);
                current_layer->W.mat[j + i * current_layer->W.cols] = original_weight;
                current_layer->W.mat[j + i * current_layer->W.cols] -= h;
                float backward_nudge_loss = xor_forward(network, &input, &truth);
                current_layer->W.mat[j + i * current_layer->W.cols] = original_weight;

                float symmetric_gradient = (forward_nudge_loss - backward_nudge_loss) / (2.0f * h);
                float relative_error =
                    fabsf(symmetric_gradient - weight_gradient) /
                    (fmaxf(fabsf(symmetric_gradient), fabsf(weight_gradient)) + add_den);
                if (relative_error < threshold) {
                    printf("PASS Relative gradient error (%g) is within tolerance for layer %zu "
                           "weight at row "
                           "%d, col %d\n",
                           relative_error, (layer_ind + 1), i, j);
                } else {
                    fail_counter++;
                    printf("FAIL Relative gradient error (%g) is greater than tolerance for layer "
                           "%zu weight at "
                           "row %d, col %d\n",
                           relative_error, (layer_ind + 1), i, j);
                }
            }
        }
        for (int i = 0; i < current_layer->b.cols; i++) {
            counter++;
            xor_forward(network, &input, &truth);
            xor_backward(network, &input, &truth);
            float bias_gradient = current_layer->db.mat[i];

            float original_bias = current_layer->b.mat[i];
            current_layer->b.mat[i] += h;
            float forward_nudge_loss = xor_forward(network, &input, &truth);
            current_layer->b.mat[i] = original_bias;
            current_layer->b.mat[i] -= h;
            float backward_nudge_loss = xor_forward(network, &input, &truth);
            current_layer->b.mat[i] = original_bias;

            float symmetric_gradient = (forward_nudge_loss - backward_nudge_loss) / (2.0f * h);
            float relative_error =
                fabsf(symmetric_gradient - bias_gradient) /
                (fmaxf(fabsf(symmetric_gradient), fabsf(bias_gradient)) + add_den);
            if (relative_error < threshold) {
                printf("PASS Relative gradient error (%g) is within tolerance for layer %zu "
                       "bias component %d",
                       relative_error, (layer_ind + 1), i);
            } else {
                fail_counter++;
                printf("FAIL Relative gradient error (%g) is greater than tolerance for layer "
                       "%zu bias component %d",
                       relative_error, (layer_ind + 1), i);
            }
        }
    }

    mat_free(&input);
    mat_free(&truth);

    printf("%d tests, %d failed\n", counter, fail_counter);
    Counts counts = {.counter = counter, .fail_counter = fail_counter};
    return counts;
}
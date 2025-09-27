#include "../linear-regression.h"
#include <iostream>
#include <vector>
#include <iomanip>
#include <Eigen/Dense>

int main() {
    // Normalized problem: Student score prediction
    // y = 0.6 * study_hours + 0.3 * attendance_rate + 0.1 * prev_score
    // All features normalized to [0,1] range
    std::cout << "Linear Regression: Student Score Prediction" << std::endl;
    std::cout << "Features: study_hours, attendance_rate, prev_score (normalized)" << std::endl << std::endl;

    // Training data: normalized features [0,1] -> score [0,1]
    // Generate 100 samples with the same underlying relationship
    Eigen::MatrixXd X(100, 3);
    Eigen::VectorXd y(100);

    for (int i = 0; i < 100; i++) {
        double study = static_cast<double>(rand()) / RAND_MAX;
        double attendance = static_cast<double>(rand()) / RAND_MAX;
        double prev_score = static_cast<double>(rand()) / RAND_MAX;

        X(i, 0) = study;
        X(i, 1) = attendance;
        X(i, 2) = prev_score;

        // Add small amount of noise to make it realistic
        //double noise = (static_cast<double>(rand()) / RAND_MAX - 0.5) * 0.02;
        int noise = 0;
        y(i) = 0.6 * study + 0.3 * attendance + 0.1 * prev_score + noise;
    }
    // Train model with better hyperparameters
    djayco_learn::Linear_regression model(0.1, 5000, 3);
    model.fit(X, y, 100000);

    std::cout << "Learned parameters:" << std::endl;
    model.print_params();
    std::cout << "Expected: weights=[0.6, 0.3, 0.1], bias=0" << std::endl << std::endl;

    // Test predictions
    std::cout << "Test predictions:" << std::endl;
    std::vector<std::vector<double>> test_cases = {
        {1.0, 1.0, 1.0},  // Perfect student -> should predict ~1.0
        {0.0, 0.0, 0.0},  // Poor student -> should predict ~0.0
        {0.5, 0.5, 0.5}   // Average student -> should predict ~0.5
    };

    for (size_t i = 0; i < test_cases.size(); i++) {
        Eigen::MatrixXd test_X(1, 3);
        test_X << test_cases[i][0], test_cases[i][1], test_cases[i][2];

        Eigen::MatrixXd pred = model.predict(test_X);
        double expected = 0.6 * test_cases[i][0] + 0.3 * test_cases[i][1] + 0.1 * test_cases[i][2];

        std::cout << "Input: [" << test_cases[i][0] << ", " << test_cases[i][1]
                  << ", " << test_cases[i][2] << "] -> Predicted: "
                  << std::fixed << std::setprecision(3) << pred(0,0)
                  << ", Expected: " << expected << std::endl;
    }

    std::cout << "\nActual y values:" << std::endl;
    std::cout << y.transpose() << std::endl;

    std::cout << "\nPredicted y values:" << std::endl;
    Eigen::MatrixXd predictions = model.predict(X);
    std::cout << predictions.transpose() << std::endl;

    return 0;
}

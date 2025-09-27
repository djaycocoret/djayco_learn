#ifndef RANDOM_H_
#define RANDOM_H_

#include <random>

inline double randomDouble(double min, double max) {
    static std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> dist(min, max);
    return dist(rng);
}

#endif

#ifndef MATRIX_H_
#define MATRIX_H_

#include <vector>
#include <string>
#include <iostream>
#include <cmath>

namespace djaycocoret {
    class Matrix {
        std::vector<double> data;
        size_t rows, columns;
        Matrix(const int rows, const int columns);

        public:
            Matrix() {};

            Matrix(const int rows, const int columns, const double min, const double max, bool random);
            Matrix(const std::vector<std::vector<double>>& arr);
            Matrix(const std::vector<double>& flat_data);


            double& operator()(size_t row, size_t column);
            const double& operator()(size_t row, size_t column) const;

            Matrix operator+(const Matrix& other) const;
            Matrix operator+(const double& scalar) const;
            Matrix operator+(const std::vector<double>& other) const;

            Matrix operator-() const;
            Matrix operator-(const Matrix& other) const;
            Matrix operator-(const double& scalar) const;

            Matrix operator*(const Matrix& other) const;
            Matrix operator*(const std::vector<double>& vector) const;
            Matrix operator*(const double& scalar) const;

            Matrix operator/(const double& scalar) const;

            Matrix elementwise_exp() const;
            Matrix elementwise_inverse() const;



            Matrix transpose() const;

            size_t get_rows() const;
            size_t get_columns() const;

            void print_matrix() const;
            std::string return_string() const;
    };

    inline Matrix::Matrix(const int rows, const int columns, const double min, const double max, bool random) {
        double value = 0; //random or zeros
        this->rows = rows;
        this->columns = columns;
        for (int i = 0; i < columns * rows; i++) {
            if (random) {
                data.push_back(randomDouble(min, max));
            } else {
                data.push_back(value);
            }

        }

    }

    inline Matrix::Matrix(const std::vector<std::vector<double>>& arr) {
        if (arr.empty()) return;

        rows = arr.size();
        columns = arr[0].size();

        for (size_t i = 0; i < arr.size(); i++) {
            if (arr[i].size() != columns) {
                throw std::invalid_argument("All rows must have the same number of columns");
            }
        }

        data.reserve(rows * columns);
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < columns; j++) {
                data.push_back(arr[i][j]);
            }
        }
    }

    inline Matrix::Matrix(const std::vector<double>& flat_data)
        : rows(flat_data.size()), columns(1) {

        this->data = flat_data;
    }

    inline Matrix::Matrix(const int rows, const int columns)
        :rows(rows), columns(columns) {
            this->data.resize(rows*columns);
        }

    const inline double& Matrix::operator()(size_t row, size_t column) const {
        //returns index
        return data[row * columns + column];
    }

    inline double& Matrix::operator()(size_t row, size_t column) {
        return data[row * columns + column];
    }

    inline Matrix Matrix::operator+(const Matrix& other) const {

        if (this->columns != other.columns || this->rows != other.rows || this->data.size() != other.data.size()) {
            throw std::invalid_argument("dimensions must match for addition");
        }

        Matrix new_matrix(this->rows, this->columns);
        for (size_t i = 0; i < new_matrix.rows; i++) {
            for (size_t j = 0; j < new_matrix.columns; j++) {
                new_matrix(i, j) = this->operator()(i, j) + other(i, j);
            }
        }
        return new_matrix;
    }

    inline Matrix Matrix::operator+(const std::vector<double>& vector) const {
        //need to check if operation is allowed

        Matrix new_matrix(this->rows, 1);
        for (size_t i = 0; i < new_matrix.rows; i++) {
            for (size_t j = 0; j < new_matrix.columns; j++) {
                new_matrix(i, j) = this->operator()(i, j) + vector[j];
            }
        }
        return new_matrix;
    }

    inline Matrix Matrix::operator+(const double& scalar) const {
        Matrix new_matrix(this->rows, this->columns);
        for (size_t i = 0; i < new_matrix.rows; i++) {
            for (size_t j = 0; j < new_matrix.columns; j++) {
                new_matrix(i, j) = this->operator()(i, j) + scalar;
            }
        }
        return new_matrix;
    }

    inline Matrix Matrix::operator-() const {
        Matrix new_matrix(this->rows, this->columns);
        for (size_t i = 0; i < this->data.size(); i++) {
            new_matrix.data[i] = -1 * this->data[i];
        }

        return new_matrix;
    }

    inline Matrix Matrix::operator-(const Matrix& other) const {
        if (this->columns != other.columns || this->rows != other.rows) {
                throw std::invalid_argument("Matrix dimensions must match for subtraction");
            }
        return *this + ( - other); //have to check time complexity compared to doing manual substraction
    }

    inline Matrix Matrix::operator-(const double& scalar) const {
        return *this + ( - scalar);
    }

    inline Matrix Matrix::transpose() const {
        Matrix result(this->columns, this->rows);

        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < columns; j++) {
                result(j, i) = (*this)(i, j);
            }
        }
        return result;
    }

    inline Matrix Matrix::elementwise_exp() const {
        Matrix new_matrix(this->rows, this->columns);
        for (size_t i = 0; i < new_matrix.rows; i++) {
            for (size_t j = 0; j < new_matrix.columns; j++) {
                new_matrix(i, j) = std::exp(this->operator()(i, j));
            }
        }
        return new_matrix;
    }

    inline Matrix Matrix::elementwise_inverse() const {
        Matrix new_matrix(this->rows, this->columns);
        for (size_t i = 0; i < new_matrix.rows; i++) {
            for (size_t j = 0; j < new_matrix.columns; j++) {
                new_matrix(i, j) = 1 / this->operator()(i, j);
            }
        }
        return new_matrix;
    }

    inline void Matrix::print_matrix() const {
        for (size_t i = 0; i < this->rows; i++) {
            std::cout << "[";
            for (size_t j = 0; j < this->columns - 1; j++) {
                std::cout << this->data[i * this->columns + j] << ", ";
            }
            std::cout << this->data[i * this->columns + (this->columns - 1)] << "]" << std::endl;
        }
    }

    inline std::string Matrix::return_string() const {
        std::string string;
        for (size_t i = 0; i < this->rows; i++) {
            string += "[";
            for (size_t j = 0; j < this->columns - 1; j++) {
                string += std::to_string(this->data[i * this->columns + j]) + ", ";
            }
            string += std::to_string(this->data[i * this->columns + (this->columns - 1)]) + "] \n";
        }
        return string;
    }

    inline Matrix Matrix::operator*(const Matrix& other) const {
        if (this->columns != other.rows) {
                throw std::invalid_argument("dimensions incompatible for multiplication");
            }

        Matrix new_matrix(this->rows, other.columns);

        for (size_t i = 0; i < this->rows; i++) {
                for (size_t j = 0; j < other.columns; j++) {
                    double sum = 0;
                    for (size_t k = 0; k < this->columns; k++) {
                        sum += this->operator()(i,k) * other(k,j);
                    }
                    new_matrix(i,j) = sum;
                }
            }
        return new_matrix;
    }

    inline Matrix Matrix::operator*(const std::vector<double>& vector) const {
        Matrix new_matrix(this->rows, 1); // assuming column vector

        for (size_t i = 0; i < this->rows; i++) {
            double sum = 0;
            for (size_t j = 0; j < this->columns; j++) {
                sum += this->operator()(i,j) * vector[j];
            }
            new_matrix(i, 0) = sum;
        }
        return new_matrix;
    }

    inline Matrix Matrix::operator*(const double& scalar) const {
        Matrix new_matrix(this->rows, this->columns);

        for (size_t i = 0; i < new_matrix.data.size(); i++) {
            new_matrix.data[i] = this->data[i] * scalar;
        }
        return new_matrix;
    }


    inline size_t Matrix::get_rows() const {
        return this->rows;
    }
    inline size_t Matrix::get_columns() const {
        return this->columns;
    }

    inline Matrix Matrix::operator/(const double& scalar) const {
        Matrix new_matrix(this->rows, this->columns);

        for (size_t i = 0; i < new_matrix.data.size(); i++) {
            new_matrix.data[i] = this->data[i] / scalar;
        }
        return new_matrix;
    }
}

#endif // end matrix

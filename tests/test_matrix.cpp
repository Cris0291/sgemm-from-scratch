#include "matrix.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <utility>

TEST(MatrixTests, PaddedCanariesTest) {
  // Arrange
  MatrixHandler<float> matrix_handler{100,          50,
                                      1000,         FillPolicy::RealValue,
                                      {0.0, 100.0}, PaddingPolicy::FloatNaN};
  const float *matrix{matrix_handler.data()};
  auto [row, column, column_padded]{matrix_handler.dimensions()};

  // Assert
  for (int i{}; i < row; ++i) {
    for (int j{}; j < column_padded; ++j) {
      if (j >= column) {
        EXPECT_TRUE(std::isnan(matrix[i * column_padded + j]));
      } else {
        EXPECT_FALSE(std::isnan(matrix[i * column_padded + j]));
      }
    }
  }
}

TEST(MatrixTests, PointerAligment) {
  // Arrange
  MatrixHandler<float> matrix_handler{100,          100,
                                      1000,         FillPolicy::RealValue,
                                      {0.0, 100.0}, PaddingPolicy::FloatNaN};
  auto [row, column, column_padded]{matrix_handler.dimensions()};
  std::size_t CACHE_LINE_SIZE{64};
  std::size_t cacheline_total_elements{CACHE_LINE_SIZE / sizeof(float)};

  // Act
  const float *matrix{matrix_handler.data()};
  std::uintptr_t matrix_addr{reinterpret_cast<std::uintptr_t>(matrix)};

  // Assert
  EXPECT_TRUE(column_padded >= column);
  EXPECT_TRUE((column_padded % cacheline_total_elements) == 0);
  EXPECT_TRUE((matrix_addr & (CACHE_LINE_SIZE - 1)) == 0);
}

TEST(MatrixTests, LMinimumMultiple) {
  // Arrange
  MatrixHandler<float> matrix_handler{100,          100,
                                      1000,         FillPolicy::RealValue,
                                      {0.0, 100.0}, PaddingPolicy::FloatNaN};

  // Act
  auto [row, column, column_padded]{matrix_handler.dimensions()};
  std::size_t CACHE_LINE_SIZE{64};
  std::size_t alignment{CACHE_LINE_SIZE / sizeof(float)};
  std::size_t expected{(column + alignment - 1) & ~(alignment - 1)};

  // Assert
  EXPECT_GE(column_padded, column);
  EXPECT_EQ(column_padded, expected);
}

TEST(MatrixTests, InitMatixIntegralFLoat) {
  // Arrange
  MatrixHandler<float> matrix_handler{100,      100,
                                      1000,     FillPolicy::IntegerValue,
                                      {4, 100}, PaddingPolicy::FloatSentinel,
                                      1.0};
  const float *matrix{matrix_handler.data()};
  auto [row, column, column_padded]{matrix_handler.dimensions()};

  // Assert
  for (int i{}; i < row; ++i) {
    for (int j{}; j < column_padded; ++j) {
      if (j >= column) {
        EXPECT_EQ(matrix[i * column_padded + j], 1.0);
        EXPECT_TRUE(std::isfinite(matrix[i * column_padded + j]));
      } else {
        EXPECT_EQ(matrix[i * column_padded + j],
                  static_cast<int>(matrix[i * column_padded + j]));
        EXPECT_GE(100.0, matrix[i * column_padded + j]);
        EXPECT_LE(4.0, matrix[i * column_padded + j]);
      }
    }
  }
}

TEST(MatrixTests, SubMatrixOriginTest) {
  // Arrange
  std::size_t row{70};
  std::size_t column{40};
  int seed{785};

  std::size_t init_x{0};
  std::size_t init_y{0};
  std::size_t sub_x{10};
  std::size_t sub_y{7};

  MatrixHandler<float> matrix_handler{
      row,          column,
      seed,         FillPolicy::RealValue,
      {4.5, 100.7}, PaddingPolicy::FloatSentinel,
      1.0};

  const float *matrix{matrix_handler.data()};
  auto [row_matrix, column_matrix, column_padded]{matrix_handler.dimensions()};

  // Act
  auto [sub_matrix, sub_row, sub_column]{
      matrix_handler.create_submatrix(init_x, init_y, sub_x, sub_y)};

  // Assert
  EXPECT_EQ(matrix[0 * column_padded + 0], sub_matrix[0 * column_padded + 0]);
}

TEST(MatrixTests, SubMatrixLastElement) {
  // Arrange
  std::size_t row{120};
  std::size_t column{140};
  int seed{785};

  std::size_t init_x{118};
  std::size_t init_y{138};
  std::size_t sub_x{2};
  std::size_t sub_y{2};

  MatrixHandler<float> matrix_handler{row,         column,
                                      seed,        FillPolicy::RealValue,
                                      {3.5, 99.3}, PaddingPolicy::FloatSentinel,
                                      1.0};

  const float *matrix{matrix_handler.data()};
  auto [row_matrix, column_matrix, column_padded]{matrix_handler.dimensions()};

  // Act
  auto [sub_matrix, sub_row, sub_column]{
      matrix_handler.create_submatrix(init_x, init_y, sub_x, sub_y)};

  // Assert
  EXPECT_EQ(matrix[row * column_padded + column],
            sub_matrix[sub_x * column_padded + sub_y]);
}

TEST(MatrixTests, SubMatrix1x1Block) {
  // Arrange
  std::size_t row{37};
  std::size_t column{77};
  int seed{85};

  std::size_t init_x{1};
  std::size_t init_y{10};
  std::size_t sub_x{1};
  std::size_t sub_y{1};

  MatrixHandler<float> matrix_handler{row,         column,
                                      seed,        FillPolicy::RealValue,
                                      {7.7, 50.8}, PaddingPolicy::FloatSentinel,
                                      1.0};

  const float *matrix{matrix_handler.data()};
  auto [row_matrix, column_matrix, column_padded]{matrix_handler.dimensions()};

  // Act
  auto [sub_matrix, sub_row, sub_column]{
      matrix_handler.create_submatrix(init_x, init_y, sub_x, sub_y)};

  // Assert
  EXPECT_EQ(matrix[1 * column_padded + 10], sub_matrix[0]);
}

TEST(MatrixTests, SubMatrixMatchAddress) {
  // Arrange
  std::size_t row{48};
  std::size_t column{97};
  int seed{85};

  std::size_t init_x{11};
  std::size_t init_y{10};
  std::size_t sub_x{13};
  std::size_t sub_y{21};

  MatrixHandler<float> matrix_handler{row,         column,
                                      seed,        FillPolicy::RealValue,
                                      {7.7, 50.8}, PaddingPolicy::FloatSentinel,
                                      1.0};

  float *matrix{matrix_handler.data()};
  auto [row_matrix, column_matrix, column_padded]{matrix_handler.dimensions()};

  // Act
  auto [sub_matrix, sub_row, sub_column]{
      matrix_handler.create_submatrix(init_x, init_y, sub_x, sub_y)};

  // Assert

  float *ptr{matrix};
  ptr += (init_x * column_padded + init_y);

  for (int i{}; i < row_matrix; ++i) {
    for (int j{}; j < column_matrix; ++j) {
      if ((i >= init_x && i < init_x + sub_row) &&
          (j >= init_y && j < init_y + sub_column)) {
        ptr += 1;
        sub_matrix += 1;

        EXPECT_EQ(ptr, sub_matrix);
      }
    }
  }
}

TEST(MatrixTests, SubMatrixSameValues) {
  // Arrange
  std::size_t row{48};
  std::size_t column{97};
  int seed{85};

  std::size_t init_x{11};
  std::size_t init_y{10};
  std::size_t sub_x{13};
  std::size_t sub_y{21};

  MatrixHandler<float> matrix_handler{row,         column,
                                      seed,        FillPolicy::RealValue,
                                      {7.7, 50.8}, PaddingPolicy::FloatSentinel,
                                      1.0};

  float *matrix{matrix_handler.data()};
  auto [row_matrix, column_matrix, column_padded]{matrix_handler.dimensions()};

  // Act
  auto [sub_matrix, sub_row, sub_column]{
      matrix_handler.create_submatrix(init_x, init_y, sub_x, sub_y)};

  // Assert

  float *ptr{matrix};
  ptr += (init_x * column_padded + init_y);

  for (int i{}; i < row_matrix; ++i) {
    for (int j{}; j < column_matrix; ++j) {
      if ((i >= init_x && i < init_x + sub_row) &&
          (j >= init_y && j < init_y + sub_column)) {
        std::size_t sub_i{i - init_x};
        std::size_t sub_j{j - init_y};

        EXPECT_EQ(matrix[i * column_padded + j],
                  sub_matrix[sub_i * column_padded + sub_j]);
      }
    }
  }
}

TEST(MatrixTests, MovedMatrixTestAddress) {
  // Arrange
  MatrixHandler<float> matrix_handler{100,          50,
                                      1000,         FillPolicy::RealValue,
                                      {0.0, 100.0}, PaddingPolicy::FloatNaN};
  const float *matrix{matrix_handler.data()};

  // Act
  MatrixHandler<float> matrix_moved{std::move(matrix_handler)};

  // Assert
  EXPECT_EQ(matrix_moved.data(), matrix);
  EXPECT_EQ(matrix_handler.data(), nullptr);
}

TEST(MatrixTests, MovedMatrixTestDimensions) {
  // Arrange
  MatrixHandler<float> matrix_handler{100,          50,
                                      1000,         FillPolicy::RealValue,
                                      {0.0, 100.0}, PaddingPolicy::FloatNaN};
  const float *matrix{matrix_handler.data()};
  auto [row, column, column_padded]{matrix_handler.dimensions()};

  // Act
  MatrixHandler<float> matrix_moved{std::move(matrix_handler)};
  auto [row_moved, column_moved,
        column_padded_moved]{matrix_handler.dimensions()};

  auto [row_new_matrix, column_new_matrix,
        column_padded_new_matrix]{matrix_moved.dimensions()};

  // Assert
  EXPECT_EQ(row_moved, 0);
  EXPECT_EQ(column_moved, 0);
  EXPECT_EQ(column_padded_moved, 0);
  EXPECT_EQ(row_new_matrix, row);
  EXPECT_EQ(column_new_matrix, column);
  EXPECT_EQ(column_padded_new_matrix, column_padded);
}

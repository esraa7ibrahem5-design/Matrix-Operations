// test_determinant.cpp - Student 4
// Determinant + square check + singular check (supports complex values)
// Needs Matrix.h in the same folder.
#include <iostream>
#include <cmath>
#include "Matrix.h"
using namespace std;

// Returns true if the matrix is square and its size is valid
bool isValidSquare(const Matrix &m) {
    return m.isSquare() && m.getRows() > 0 && m.getRows() <= MAX_SIZE;
}

// Calculates the determinant using Gaussian elimination.
// m            : the input matrix (not modified)
// detRe, detIm : real and imaginary parts of the result
// singular     : true if the matrix has no inverse
// Returns false if the matrix is not square (the caller prints ERROR).
bool determinant(const Matrix &m, double &detRe, double &detIm, bool &singular) {
    if (!isValidSquare(m))
        return false;

    int n = m.getRows();
    static double a[MAX_SIZE][MAX_SIZE]; // working copy: real parts
    static double b[MAX_SIZE][MAX_SIZE]; // working copy: imaginary parts
    double colMax[MAX_SIZE] = {0};       // largest value in each column

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            Complex value = m.get(i, j);
            a[i][j] = value.getRe();
            b[i][j] = value.getIm();
            double size = hypot(a[i][j], b[i][j]);
            if (size > colMax[j])
                colMax[j] = size;
        }
    }

    detRe = 1;
    detIm = 0;
    singular = false;

    for (int k = 0; k < n; k++) {
        // 1) choose the row with the largest value in column k (pivot)
        int p = k;
        for (int i = k + 1; i < n; i++)
            if (hypot(a[i][k], b[i][k]) > hypot(a[p][k], b[p][k]))
                p = i;

        // 2) if the pivot is (almost) zero, the determinant is zero.
        //    "almost" is needed because float values are not exact.
        if (hypot(a[p][k], b[p][k]) <= 1e-7 * colMax[k]) {
            detRe = 0;
            detIm = 0;
            singular = true;
            return true;
        }

        // 3) swapping two rows changes the sign of the determinant
        if (p != k) {
            for (int j = 0; j < n; j++) {
                double t = a[k][j]; a[k][j] = a[p][j]; a[p][j] = t;
                t = b[k][j]; b[k][j] = b[p][j]; b[p][j] = t;
            }
            detRe = -detRe;
            detIm = -detIm;
        }

        // 4) det = det * pivot   (complex multiplication)
        double pr = a[k][k], pi = b[k][k];
        double newRe = detRe * pr - detIm * pi;
        double newIm = detRe * pi + detIm * pr;
        detRe = newRe;
        detIm = newIm;

        // 5) make all values below the pivot equal to zero
        double den = pr * pr + pi * pi;
        for (int i = k + 1; i < n; i++) {
            // factor = a[i][k] / pivot   (complex division)
            double fr = (a[i][k] * pr + b[i][k] * pi) / den;
            double fi = (b[i][k] * pr - a[i][k] * pi) / den;
            for (int j = k; j < n; j++) {
                double oldRe = a[k][j], oldIm = b[k][j];
                a[i][j] -= fr * oldRe - fi * oldIm;
                b[i][j] -= fr * oldIm + fi * oldRe;
            }
        }
    }

    // remove tiny rounding leftovers, e.g. 5+1e-16i should be 5
    if (fabs(detIm) <= 1e-12 * fabs(detRe)) detIm = 0;
    if (fabs(detRe) <= 1e-12 * fabs(detIm)) detRe = 0;
    return true;
}

// Helper for the Inverse part: true if a SQUARE matrix has no inverse.
// Check isValidSquare() first; a non-square matrix returns false here.
bool isSingular(const Matrix &m) {
    double detRe, detIm;
    bool singular = false;
    determinant(m, detRe, detIm, singular);
    return singular;
}

// Prints a real or complex value, e.g. 15.2 or 3-2i
void printValue(double r, double i) {
    if (r == 0) r = 0; // avoid printing -0
    if (i == 0) cout << r;
    else {
        if (r != 0) cout << r;
        if (r != 0 && i > 0) cout << "+";
        cout << i << "i";
    }
}

// ---------------------------- Test main ----------------------------
static Matrix m; // static because the object is large

void runTest(const char *name, double expRe, double expIm, bool expSingular) {
    double dr, di;
    bool singular;
    cout << name << " : ";
    if (!determinant(m, dr, di, singular)) {
        cout << "FAIL" << endl;
        return;
    }
    printValue(dr, di);
    bool pass = fabs(dr - expRe) < 1e-4 && fabs(di - expIm) < 1e-4
                && singular == expSingular;
    cout << (singular ? " (singular)" : "") << (pass ? "  PASS" : "  FAIL") << endl;
}

// For non-square matrices: the correct result is ERROR
void runErrorTest(const char *name) {
    double dr, di;
    bool singular;
    cout << name << " : ";
    if (!determinant(m, dr, di, singular))
        cout << "ERROR  PASS" << endl;
    else
        cout << "FAIL" << endl;
}

int main() {
    // Test 1: example 4 from the project: [1 -2.5;4 5.2]
    m.setSize(2, 2);
    m.set(0, 0, Complex(1, 0)); m.set(0, 1, Complex(-2.5, 0));
    m.set(1, 0, Complex(4, 0)); m.set(1, 1, Complex(5.2, 0));
    runTest("Test 1 (2x2)", 15.2, 0, false);

    // Test 2: needs a row swap: [0 1;1 0]
    m.setSize(2, 2);
    m.set(0, 1, Complex(1, 0)); m.set(1, 0, Complex(1, 0));
    runTest("Test 2 (row swap)", -1, 0, false);

    // Test 3: singular: [1 2 3;4 5 6;7 8 9]
    m.setSize(3, 3);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            m.set(i, j, Complex(i * 3 + j + 1, 0));
    runTest("Test 3 (singular)", 0, 0, true);

    // Test 4: singular with decimals: [0.1 0.2 0.3;0.4 0.5 0.6;0.7 0.8 0.9]
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            m.set(i, j, Complex((i * 3 + j + 1) / 10.0, 0));
    runTest("Test 4 (singular decimals)", 0, 0, true);

    // Test 5: complex: [1+i 2;3 4-i]  ->  -1+3i
    m.setSize(2, 2);
    m.set(0, 0, Complex(1, 1)); m.set(0, 1, Complex(2, 0));
    m.set(1, 0, Complex(3, 0)); m.set(1, 1, Complex(4, -1));
    runTest("Test 5 (complex)", -1, 3, false);

    // Test 6: not square (example 7 from the project is 2x3)
    m.setSize(2, 3);
    runErrorTest("Test 6 (2x3)");

    // Test 7: largest size, identity matrix
    m.setSize(MAX_SIZE, MAX_SIZE);
    for (int i = 0; i < MAX_SIZE; i++)
        m.set(i, i, Complex(1, 0));
    runTest("Test 7 (100x100)", 1, 0, false);

    return 0;
}

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
using namespace std;

int square(int x) { return x * x; }

double mean(const vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s / v.size();
}

void minmax(const vector<int>& v, int& lo, int& hi) {
    lo = v[0];
    hi = v[0];
    for (size_t i = 1; i < v.size(); i++) {
        lo = min(lo, v[i]);
        hi = max(hi, v[i]);
    }
}

int main() {
    int total = 0;
    for (int i = 1; i <= 10; ++i) total += i;
    cout << "sum " << total << endl;
    cout << 7 / 2 << " " << -7 / 2 << " " << -7 % 2 << " " << 7.0 / 2 << "\n";
    vector<int> v = {5, 3, 9, 1};
    v.push_back(7);
    int lo, hi;
    minmax(v, lo, hi);
    cout << lo << " " << hi << " " << v.size() << endl;
    sort(v.begin(), v.end());
    for (int x : v) cout << x << " ";
    cout << endl;
    vector<double> d = {1.5, 2.5, 3.0};
    cout << mean(d) << " " << sqrt(2.0) << endl;
    string s = "C++";
    s += " in Apsi";
    cout << s << " " << s.length() << endl;
    int k = 0;
    while (k < 5) {
        k++;
        if (k == 2) continue;
        if (k == 4) break;
        cout << "k " << k << endl;
    }
    for (int i = 10; i > 0; i -= 4) cout << i << " ";
    cout << endl;
    cout << (square(4) > 10 ? "big" : "small") << endl;
    return 0;
}

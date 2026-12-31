#include <iostream>
#include <vector>
#include <map>
using namespace std;

struct Point {
    double x, y;
    Point(double a, double b) : x(a), y(b) {}
    double dot(const Point& o) const { return x * o.x + y * o.y; }
    void scale(double k) { x *= k; y *= k; }
};

int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

int main() {
    Point p(1.0, 2.0), q(3.0, 4.0);
    cout << p.dot(q) << endl;
    p.scale(2.0);
    cout << p.x << " " << p.y << endl;
    map<string, int> counts;
    vector<string> words = {"a", "b", "a", "c", "a"};
    for (const string& w : words) counts[w] += 1;
    cout << counts["a"] << " " << counts.count("z") << " " << counts.size() << endl;
    vector<vector<int>> grid(3, vector<int>(2, 0));
    grid[1][1] = 5;
    cout << grid[1][1] + grid[2][0] << " " << grid.size() << endl;
    switch (fib(10) % 3) {
        case 0: cout << "zero" << endl; break;
        case 1: cout << "one" << endl; break;
        default: cout << "two" << endl; break;
    }
    printf("%d %.3f %s\n", fib(10), 3.14159, "ok");
    return 0;
}

#include <algorithm>
#include <iostream>
#include <map>
#include <string>
#include <vector>

template <typename T>
std::vector<T> top_n(std::map<std::string, T> const& m, std::size_t n) {
    std::vector<std::pair<std::string, T>> v(m.begin(), m.end());
    std::partial_sort(v.begin(), v.begin() + std::min(n, v.size()), v.end(),
                      [](auto const& a, auto const& b) { return a.second > b.second; });
    std::vector<T> out;
    for (std::size_t i = 0; i < std::min(n, v.size()); ++i) out.push_back(v[i].second);
    return out;
}

int main() {
    std::map<std::string, int> m{{"a", 3}, {"b", 9}, {"c", 5}};
    for (int x : top_n(m, 2)) std::cout << x << ' ';
    std::cout << std::endl;
}

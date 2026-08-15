#include <opencv2/opencv.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

constexpr int W = 640;
constexpr int H = 480;
constexpr double PALM_R = 60.0;
constexpr double COUPLE = 0.67;
constexpr double PI = 3.14159265358979323846;
const std::array<double, 3> LEN = {90.0, 70.0, 40.0};
const std::array<double, 3> BASES = {-30.0 * PI / 180, -90.0 * PI / 180, -150.0 * PI / 180};
const cv::Scalar SKIN(150, 180, 220);

struct Q {
    double mcp;
    double pip;
};

static double rad(double d) { return d * PI / 180.0; }

cv::Point2d basePoint(const cv::Point2d& c, double base) {
    return {c.x + PALM_R * 0.6 * std::cos(base), c.y + PALM_R * 0.6 * std::sin(base)};
}

std::array<cv::Point2d, 4> fkPoints(const Q& q, double base, const cv::Point2d& c) {
    std::array<cv::Point2d, 4> p;
    p[0] = basePoint(c, base);
    double a1 = base + rad(q.mcp);
    double a2 = a1 + rad(q.pip);
    double a3 = a2 + COUPLE * rad(q.pip);
    p[1] = {p[0].x + LEN[0] * std::cos(a1), p[0].y + LEN[0] * std::sin(a1)};
    p[2] = {p[1].x + LEN[1] * std::cos(a2), p[1].y + LEN[1] * std::sin(a2)};
    p[3] = {p[2].x + LEN[2] * std::cos(a3), p[2].y + LEN[2] * std::sin(a3)};
    return p;
}

cv::Mat renderHand(const std::array<Q, 3>& q, cv::Point center = {320, 300}) {
    cv::Mat img = cv::Mat::zeros(H, W, CV_8UC3);
    cv::circle(img, center, static_cast<int>(PALM_R), SKIN, -1);
    const int th[3] = {15, 14, 12};
    for (int f = 0; f < 3; ++f) {
        auto p = fkPoints(q[f], BASES[f], center);
        for (int i = 0; i < 3; ++i) cv::line(img, p[i], p[i + 1], SKIN, th[i]);
    }
    return img;
}

cv::Mat augment(const cv::Mat& img, std::mt19937& rng, double& rotDeg) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    auto u = [&](double a, double b) { return a + (b - a) * U(rng); };
    cv::Mat f;
    img.convertTo(f, CV_32FC3);
    f = f * u(0.35, 1.4) + cv::Scalar::all(u(-25, 25));
    cv::Mat grad(1, W, CV_32FC3);
    double g0 = u(0.6, 1.0), g1 = u(0.9, 1.3);
    for (int x = 0; x < W; ++x) {
        float v = static_cast<float>(g0 + (g1 - g0) * x / (W - 1));
        grad.at<cv::Vec3f>(0, x) = cv::Vec3f(v, v, v);
    }
    for (int y = 0; y < H; ++y) {
        cv::Mat row = f.row(y);
        cv::multiply(row, grad, row);
    }
    cv::Mat noise(f.size(), CV_32FC3);
    cv::randn(noise, cv::Scalar::all(0), cv::Scalar::all(u(2, 10)));
    f += noise;
    cv::Mat out;
    f.convertTo(out, CV_8UC3);
    rotDeg = u(-8, 8);
    cv::Mat M = cv::getRotationMatrix2D({W / 2.0f, H / 2.0f}, rotDeg, 1.0);
    M.at<double>(0, 2) += u(-30, 30);
    M.at<double>(1, 2) += u(-30, 30);
    cv::Mat warped;
    cv::warpAffine(out, warped, M, out.size());
    return warped;
}

cv::Mat segment(const cv::Mat& img) {
    cv::Mat gray, mask;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, {7, 7}, 0);
    cv::createCLAHE(2.0, {8, 8})->apply(gray, gray);
    cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, k);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, k);
    return mask;
}

std::vector<cv::Point> largestContour(const cv::Mat& mask) {
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(mask.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    size_t best = 0;
    double ba = -1;
    for (size_t i = 0; i < cs.size(); ++i) {
        double a = cv::contourArea(cs[i]);
        if (a > ba) {
            ba = a;
            best = i;
        }
    }
    return cs.empty() ? std::vector<cv::Point>() : cs[best];
}

cv::Point2d palmCenter(const cv::Mat& mask) {
    cv::Mat dist;
    cv::distanceTransform(mask, dist, cv::DIST_L2, 5);
    cv::Point loc;
    cv::minMaxLoc(dist, nullptr, nullptr, nullptr, &loc);
    return loc;
}

std::array<cv::Point2d, 3> fingertips(const std::vector<cv::Point>& c, const cv::Point2d& ctr, double rotDeg) {
    std::array<cv::Point2d, 3> tips;
    for (int f = 0; f < 3; ++f) {
        double target = BASES[f] - rad(rotDeg);
        double bestD = -1;
        cv::Point2d bestP = ctr;
        for (const auto& p : c) {
            double dx = p.x - ctr.x, dy = p.y - ctr.y;
            double diff = std::atan2(std::sin(std::atan2(dy, dx) - target), std::cos(std::atan2(dy, dx) - target));
            if (diff > rad(-12) && diff < rad(50)) {
                double d = std::hypot(dx, dy);
                if (d > bestD) {
                    bestD = d;
                    bestP = p;
                }
            }
        }
        double n = std::hypot(bestP.x - ctr.x, bestP.y - ctr.y) + 1e-9;
        tips[f] = {bestP.x - 6.0 * (bestP.x - ctr.x) / n, bestP.y - 6.0 * (bestP.y - ctr.y) / n};
    }
    return tips;
}

Q inverseKinematics(const cv::Point2d& target, double base, const cv::Point2d& center, Q q) {
    const double lam = 1e-2;
    for (int it = 0; it < 200; ++it) {
        cv::Point2d tip = fkPoints(q, base, center)[3];
        double ex = target.x - tip.x, ey = target.y - tip.y;
        if (std::hypot(ex, ey) < 1e-2) break;
        const double h = 1e-4;
        cv::Point2d t1 = fkPoints({q.mcp + h, q.pip}, base, center)[3];
        cv::Point2d t2 = fkPoints({q.mcp, q.pip + h}, base, center)[3];
        double J[2][2] = {{(t1.x - tip.x) / h, (t2.x - tip.x) / h}, {(t1.y - tip.y) / h, (t2.y - tip.y) / h}};
        double A00 = J[0][0] * J[0][0] + J[0][1] * J[0][1] + lam;
        double A01 = J[0][0] * J[1][0] + J[0][1] * J[1][1];
        double A11 = J[1][0] * J[1][0] + J[1][1] * J[1][1] + lam;
        double det = A00 * A11 - A01 * A01;
        double y0 = (A11 * ex - A01 * ey) / det;
        double y1 = (-A01 * ex + A00 * ey) / det;
        q.mcp = std::min(40.0, std::max(-10.0, q.mcp + J[0][0] * y0 + J[1][0] * y1));
        q.pip = std::min(80.0, std::max(0.0, q.pip + J[0][1] * y0 + J[1][1] * y1));
    }
    return q;
}

int angleToPwm(double a) {
    a = std::min(180.0, std::max(0.0, a));
    return static_cast<int>(500 + 2000.0 * a / 180.0);
}

std::array<Q, 3> track(const cv::Mat& img, double rotDeg) {
    cv::Mat mask = segment(img);
    auto c = largestContour(mask);
    cv::Point2d ctr = palmCenter(mask);
    auto tips = fingertips(c, ctr, rotDeg);
    std::array<Q, 3> out;
    for (int f = 0; f < 3; ++f) out[f] = inverseKinematics(tips[f], BASES[f], ctr, {15.0, 30.0});
    return out;
}

int main() {
    std::mt19937 rng(0);
    std::uniform_real_distribution<double> mcpD(0, 20), pipD(10, 50);
    double errSum = 0, latSum = 0;
    int n = 40;
    for (int i = 0; i < n; ++i) {
        std::array<Q, 3> truth;
        for (auto& t : truth) t = {mcpD(rng), pipD(rng)};
        double rot;
        cv::Mat img = augment(renderHand(truth), rng, rot);
        auto t0 = std::chrono::steady_clock::now();
        auto est = track(img, -rot);
        latSum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (int f = 0; f < 3; ++f) errSum += (std::abs(est[f].mcp - truth[f].mcp) + std::abs(est[f].pip - truth[f].pip)) / 6.0;
    }
    std::cout << "augmented frames: mean abs joint error " << errSum / n << " deg, " << latSum / n << " ms/frame\n";
    std::array<Q, 3> truth = {{{5, 20}, {10, 35}, {15, 45}}};
    auto est = track(renderHand(truth), 0.0);
    for (int f = 0; f < 3; ++f)
        std::cout << "finger " << f << " truth (" << truth[f].mcp << "," << truth[f].pip << ") est (" << est[f].mcp << "," << est[f].pip << ") pwm_us " << angleToPwm(est[f].mcp * 2) << "," << angleToPwm(est[f].pip * 2) << "\n";
    return 0;
}   
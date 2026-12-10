#pragma once

#include "dataset.h"

#include <string>
#include <vector>

namespace decision {

// Tek bir video icin karar / olasilik cikisi
struct Prediction {
    bool is_forged = false;                   // true = SAHTE, false = GERCEK
    double score = 0.0;                       // Opsiyonel surekli skor / olasilik [0,1] veya dal sayisi
    std::vector<std::string> triggered_rules; // Aciklanabilir karar gerekceleri

    std::string verdictLabel() const {
        return is_forged ? "SAHTE" : "GERCEK";
    }
};

// Tum bagimsiz karar agaci ve makine ogrenmesi modullerinin uygulayacagi ortak arayuz
class IClassifierModel {
public:
    virtual ~IClassifierModel() = default;

    // Modulun raporlarda gorunecek kisa adi
    virtual std::string name() const = 0;

    // Yalnizca verilen egitim ornekleriyle modeli/esikleri egitir
    virtual void fit(const std::vector<VideoSample>& train_samples) = 0;

    // Tek bir video ornegi icin SAHTE / GERCEK tahmini uretir
    virtual Prediction predict(const VideoSample& sample) const = 0;
};

} // namespace decision

#include <iostream>
#include "config.h"
#include "multi_msa_service.h"
#include "evo_model.h"

int main() {
    std::cout << "--- Starting SP_ALTERNATIVE Pipeline ---" << std::endl;
    try {
        std::vector<EvoModel> empty_models;
        Configuration config(
            empty_models,
            SopCalcTypes::EFFICIENT,
            "../../demo_data/input",
            "../../demo_data/output",
            "",
            {},
            {},
            {StatsOutput::RON_FEATURE}
        );
        multiple_msa_calc_features_and_labels(config);
        std::cout << "--- Pipeline Finished Successfully! ---" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

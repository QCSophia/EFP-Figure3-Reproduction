// Recreate fjcontrib axes from persisted constituents, without generating new events.
#include "fastjet/ClusterSequence.hh"
#include "Nsubjettiness.hh"
#include <iostream>
#include <cmath>
#include <iomanip>
#include <vector>
int main() {
    fastjet::ClusterSequence::set_fastjet_banner_stream(nullptr);
    using namespace fastjet;
    std::cout << std::setprecision(17);
    int m;
    while (std::cin >> m) {
        if (m<=0 || m>100000) return 2;
        std::vector<PseudoJet> parts;
        double pt,y,phi,S=0.;
        for (int i=0;i<m;++i) {
            if (!(std::cin >> pt >> y >> phi) || !(pt>0.)) return 3;
            parts.push_back(PtYPhiM(pt,y,phi,0.)); S+=pt;
        }
        PseudoJet jet=join(parts);
        for (int n:{1,2}) {
            contrib::Nsubjettiness probe(n,contrib::KT_Axes(),contrib::UnnormalizedMeasure(1.));
            std::cout << probe.result(jet)/S;
            for(const auto &ax:probe.currentAxes()) {
                if (ax.perp()>0.) std::cout << ' ' << ax.rap() << ' ' << ax.phi_std();
            }
            std::cout << '\n';
        }
    }
    return std::cin.eof()?0:4;
}

// EFP Figure 3: one seed per shard; commit only after successful exit.
#include "Pythia8/Pythia.h"
#include "fastjet/ClusterSequence.hh"
#include "Nsubjettiness.hh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using fastjet::PseudoJet;
using Jets = std::vector<PseudoJet>;
using Pythia8::Event;
using Pythia8::Pythia;
using std::int32_t;
using std::int64_t;
constexpr double pi = 3.14159265358979323846;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "Binary records require IEEE-754 doubles");

void require(bool condition, const char *msg) {
    if (!condition) throw std::runtime_error(msg);
}

int number(const std::string &s, int lo, int hi) {
    require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos,
            "Expected an unsigned decimal integer");
    const long long v = std::stoll(s);
    require(lo <= v && v <= hi, "Argument out of range");
    return static_cast<int>(v);
}

struct Flow {
    int64_t attempts = 0, generated = 0, pass_y = 0, selected = 0;
    int64_t neutrinos = 0, zero_pt = 0, nonfinite = 0, lightcone_fallback = 0;
    int64_t mass_roundoff = 0, zero_tau1 = 0, below_400 = 0, hadronic_pairs = 0;
    double min_pthat = 1e100, min_cut_pt = 1e100, max_tau_diff = 0;
    std::map<int,int64_t> codes;

    void print() const {
        std::ostringstream s;
        s << R"(CUTFLOW {"attempts":)" << attempts
          << R"(,"generated":)" << generated << R"(,"next_failed":)" << attempts-generated
          << R"(,"pass_y":)" << pass_y << R"(,"selected":)" << selected
          << R"(,"neutrinos":)" << neutrinos << R"(,"zero_pt":)" << zero_pt
          << R"(,"nonfinite":)" << nonfinite << R"(,"lightcone_fallback":)" << lightcone_fallback
          << R"(,"mass_roundoff":)" << mass_roundoff << R"(,"zero_tau1":)" << zero_tau1
          << R"(,"below_400":)" << below_400 << R"(,"hadronic_pairs":)" << hadronic_pairs;
        for (const auto &pair : codes) s << R"(,"code_)" << pair.first << R"(":)" << pair.second;
        std::cout << "CHECK min_pTHat_GeV=" << std::defaultfloat << std::setprecision(17)
                  << min_pthat << " min_cut_pt_GeV=" << min_cut_pt
                  << " max_tau_abs_diff=" << max_tau_diff << '\n' << s.str() << "}\n";
    }
};

enum class Sample {QCD, WW, TT};

Sample check_settings(Pythia &p) {
    auto &s = p.settings;
    require(s.mode("Beams:idA") == 2212 && s.mode("Beams:idB") == 2212 &&
            s.parm("Beams:eCM") == 13000. && s.parm("PhaseSpace:pTHatMin") == 400. &&
            s.flag("PartonLevel:MPI") && s.flag("PartonLevel:ISR") && s.flag("PartonLevel:FSR") &&
            s.flag("HadronLevel:all") && s.flag("HadronLevel:Hadronize") &&
            !s.flag("PhaseSpace:bias2Selection"), "Unexpected generator settings");
    const bool qcd = s.flag("HardQCD:all"), ww = s.flag("WeakDoubleBoson:ffbar2WW");
    const bool tt = s.flag("Top:gg2ttbar");
    require(tt == s.flag("Top:qqbar2ttbar") && qcd + ww + tt == 1, "Mixed or missing processes");
    std::cout << "PYTHIA " << PYTHIA_VERSION_INTEGER << " Tune:pp=" << s.mode("Tune:pp")
              << " Tune:ee=" << s.mode("Tune:ee") << " increaseMaximum="
              << s.flag("PhaseSpace:increaseMaximum") << " seed=" << s.mode("Random:seed") << '\n';
    if (qcd) return Sample::QCD;
    p.particleData.list(24);
    if (tt) p.particleData.list(6);
    const auto &w = *p.particleData.particleDataEntryPtr(24);
    int active = 0;
    for (int i = 0; i < w.sizeChannels(); ++i) {
        const auto &d = w.channel(i);
        if (!d.onMode()) continue;
        require(d.onMode() == 1 && d.multiplicity() == 2 &&
                std::abs(d.product(0)) >= 1 && std::abs(d.product(0)) <= 5 &&
                std::abs(d.product(1)) >= 1 && std::abs(d.product(1)) <= 5,
                "W table not restricted to both-sign hadronic decays");
        ++active;
    }
    require(active == 6, "Unexpected number of active W channels");
    return ww ? Sample::WW : Sample::TT;
}

// Check the hard process record, never match a jet to a parent.
void check_decays(const Event &proc, Sample sample, bool show) {
    int wp = 0, wm = 0;
    for (int i = 1; i < proc.size(); ++i) {
        const auto &w = proc[i];
        if (w.idAbs() != 24) continue;
        const int sign = w.id() > 0 ? 1 : -1;
        if (sign > 0) ++wp; else ++wm;
        const auto children = w.daughterList();
        require(children.size() == 2, "Wrong W daughter count");
        int a = sign * proc[children[0]].id(), b = sign * proc[children[1]].id();
        if (a < b) std::swap(a,b);
        require((a == 2 || a == 4) && (b == -1 || b == -3 || b == -5), "Wrong W decay");
        if (sample == Sample::TT) {
            const auto &t = proc[w.mother1()];
            const auto daughters = t.daughterList();
            require(t.id() == sign * 6 && daughters.size() == 2, "Wrong top parent");
            int q = sign * proc[daughters[0] == i ? daughters[1] : daughters[0]].id();
            require((daughters[0] == i || daughters[1] == i) && (q == 1 || q == 3 || q == 5),
                    "Wrong top decay");
            if (show) std::cout << "DECAY " << t.id() << " -> " << w.id() << ' ' << sign*q << '\n';
        }
        if (show) std::cout << "DECAY " << w.id() << " -> " << sign*a << ' ' << sign*b << '\n';
    }
    require(wp == 1 && wm == 1, "Missing or duplicate W pair");
}

void check_hard(Pythia &p, Sample sample, Flow &f) {
    const auto &info = p.info;
    const int c = info.code();
    const bool light = c >= 111 && c <= 116;
    require(sample == Sample::QCD ? (light || (c >= 121 && c <= 124)) :
            sample == Sample::WW ? c == 233 : (c == 601 || c == 602), "Unexpected process code");
    ++f.codes[c];
    require(info.weight() == 1., "Non-unit event weight");
    // 111-116 apply the cut with massless ME legs, then assign physical masses.
    const double pt = info.pTHat();
    const double cut_pt = light ? 0.5 * std::sqrt(info.sHat()) * std::sin(info.thetaHat()) : pt;
    require(std::isfinite(pt) && std::isfinite(cut_pt) && cut_pt >= 400. - 1e-8,
            "Invalid hard-process kinematics");
    f.min_pthat = std::min(f.min_pthat, pt);
    f.min_cut_pt = std::min(f.min_cut_pt, cut_pt);
    if (pt < 400.) ++f.below_400;
    if (sample != Sample::QCD) {
        check_decays(p.process, sample, f.generated == 1);
        ++f.hadronic_pairs;
    }
}

double wrap(double phi) {
    if (phi >= pi) phi -= 2*pi;
    if (phi < -pi) phi += 2*pi;
    return phi;
}

Jets inputs(const Event &event, Flow &f) {
    Jets particles;
    particles.reserve(256);
    for (int i = 1; i < event.size(); ++i) {
        const auto &p = event[i];
        if (!p.isFinal()) continue;
        const int id = p.idAbs();
        if (id == 12 || id == 14 || id == 16) { ++f.neutrinos; continue; }
        const double pt = p.pT();
        if (!std::isfinite(pt) || !std::isfinite(p.e()) || !std::isfinite(p.pz())) {
            ++f.nonfinite;
            throw std::runtime_error("Nonfinite visible particle");
        }
        if (pt == 0.) { ++f.zero_pt; continue; }
        // Use the original energy, not |p|. Handle light-cone cancellation via mT.
        const bool fallback = p.e() <= std::abs(p.pz());
        if (fallback) ++f.lightcone_fallback;
        const double y = fallback ? p.y() : 0.5 * std::log((p.e()+p.pz())/(p.e()-p.pz()));
        const double phi = wrap(p.phi());
        if (!std::isfinite(y) || !std::isfinite(phi)) {
            ++f.nonfinite;
            throw std::runtime_error("Nonfinite rapidity or azimuth");
        }
        particles.push_back(fastjet::PtYPhiM(pt,y,phi,0.));
    }
    return particles;
}

void close_enough(double v, double ref, const char *msg) {
    require(std::isfinite(v) && std::isfinite(ref) &&
            std::abs(v-ref) <= 1e-10 + 1e-8 * std::abs(ref), msg);
}

double tau(int n, const PseudoJet &jet, const Jets &parts, double sum_pt, Flow &f) {
    namespace fc = fastjet::contrib;
    fc::Nsubjettiness calc(n, fc::KT_Axes(), fc::UnnormalizedMeasure(1.));
    const double result = calc.result(jet) / sum_pt;
    const Jets axes = calc.currentAxes();
    require(int(axes.size()) == n && result >= 0., "Invalid subjettiness");
    // Independently sum distances, excluding padding axes for multiplicity < N.
    long double direct = 0, norm = 0;
    for (const auto &p : parts) {
        double best = std::numeric_limits<double>::infinity();
        for (const auto &a : axes) {
            if (a.perp() == 0.) continue;
            const double dr = std::hypot(p.rap()-a.rap(), wrap(p.phi_std()-a.phi_std()));
            best = std::min(best, dr);
        }
        const double pt = std::hypot(p.px(),p.py());
        direct += pt * best;
        norm += pt;
    }
    const double ref = direct / norm;
    close_enough(result, ref, "Independent tau sum mismatch");
    f.max_tau_diff = std::max(f.max_tau_diff, std::abs(result-ref));
    return result;
}

struct Truth { double mass, tau1, tau2; };

Truth truth(const PseudoJet &jet, const Jets &parts, Flow &f) {
    require(!parts.empty(), "Empty jet");
    long double e = 0, x = 0, y = 0, z = 0;
    double sum_pt = 0;
    for (const auto &p : parts) {
        x += p.px(); y += p.py(); z += p.pz(); e += p.E();
        sum_pt += p.perp();
    }
    close_enough(jet.perp(), std::hypot(x,y), "Jet vector pT mismatch");
    long double m2 = e*e - x*x - y*y - z*z;
    require(std::isfinite(m2) && sum_pt > 0., "Invalid four-vector sum");
    if (m2 < 0) {
        // Require both a roundoff bound and a positive-semidefinite pair check.
        const double tol = 64 * std::numeric_limits<double>::epsilon() * e*e;
        require(-m2 <= tol, "Spacelike jet");
        long double pair = 0;
        for (size_t i = 0; i < parts.size(); ++i) for (size_t j = 0; j < i; ++j) {
            const auto &a = parts[i], &b = parts[j];
            const double u = std::sinh((a.rap()-b.rap())/2);
            const double v = std::sin((a.phi_std()-b.phi_std())/2);
            pair += 4*a.perp()*b.perp()*(u*u+v*v);
        }
        require(pair <= tol, "Unverified negative mass squared");
        ++f.mass_roundoff;
        m2 = 0;
    }
    const double t1 = tau(1,jet,parts,sum_pt,f), t2 = tau(2,jet,parts,sum_pt,f);
    if (t1 == 0.) ++f.zero_tau1;
    return {std::sqrt(double(m2)), t1, t2};
}

void self_test() {
    Flow f;
    using fastjet::PtYPhiM;
    auto test = [&f](const Jets &v, double m, double t1, double t2) {
        const auto obs = truth(fastjet::join(v),v,f);
        close_enough(obs.mass,m,"Analytic mass");
        close_enough(obs.tau1,t1,"Analytic tau1");
        close_enough(obs.tau2,t2,"Analytic tau2");
    };
    test({PtYPhiM(4.,0.,0.)},0.,0.,0.);
    test({PtYPhiM(2.,0.,pi-0.1),PtYPhiM(2.,0.,-pi+0.1)},4*std::sin(0.1),0.1,0.);
    test({PtYPhiM(2.,-0.2,0.),PtYPhiM(2.,0.2,0.)},4*std::sinh(0.2),0.2,0.);
    const double x = 2*std::cos(0.1)+std::cos(0.5), y = std::sin(0.5);
    const double m = std::sqrt(9-x*x-y*y), t1 = (std::atan2(y,x)+0.5)/3, t2 = 0.2/3;
    Jets three = {PtYPhiM(1.,0.,-0.1),PtYPhiM(1.,0.,0.1),PtYPhiM(1.,0.,0.5)};
    test(three,m,t1,t2);
    std::reverse(three.begin(),three.end());
    test(three,m,t1,t2);
    for (auto &p : three) p *= 7.;
    test(three,7*m,t1,t2);
    three.pop_back();
    three.push_back(PtYPhiM(2.,0.,-0.1));
    three.push_back(PtYPhiM(5.,0.,-0.1));
    test(three,7*m,t1,t2);
    require(f.zero_tau1 == 1, "Zero tau1 handling");
    std::cout << "SELFTEST PASS analytic_jets=7 max_tau_abs_diff=" << f.max_tau_diff << '\n';
}

// Caller supplies a fresh unique temporary path. Never dump a padded struct.
void open_output(std::ofstream &out, const std::string &name) {
    require(!std::ifstream(name,std::ios::binary).good(), "Output already exists");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(name,std::ios::binary);
}

template<class T> void put(std::ofstream &out, T v) {
    out.write(reinterpret_cast<const char *>(&v), sizeof v);
}

void save_audit(std::ofstream &out, int64_t attempt, const Event &event) {
    int32_t count = 0;
    for (int i = 1; i < event.size(); ++i) if (event[i].isFinal()) ++count;
    put(out,attempt); put(out,count);
    for (int i = 1; i < event.size(); ++i) {
        const auto &p = event[i];
        if (!p.isFinal()) continue;
        put(out,int32_t(p.id()));
        put(out,p.px()); put(out,p.py()); put(out,p.pz()); put(out,p.e());
    }
}

void generate(const std::string &card, int seed, int count, const std::string &name, int k) {
    Pythia p;
    require(p.readFile(card) && p.readString("Random:setSeed = on") &&
            p.readString("Random:seed = " + std::to_string(seed)), "Invalid card or seed");
    require(p.init(), "PYTHIA initialization failed");
    const Sample sample = check_settings(p);
    std::ofstream out, audit;
    open_output(out,name);
    if (k) open_output(audit,name+".audit");
    Flow f;
    int failures = 0;
    const fastjet::JetDefinition def(fastjet::antikt_algorithm,0.8,fastjet::E_scheme);
    try {
        while (f.selected < count) {
            require(++f.attempts < 1000000000, "Attempt ID overflow");
            if (!p.next()) {
                require(++failures < 10, "Ten consecutive PYTHIA failures");
                continue;
            }
            failures = 0;
            ++f.generated;
            check_hard(p,sample,f);
            const Jets particles = inputs(p.event,f);
            if (particles.empty()) continue;
            const fastjet::ClusterSequence cs(particles,def);
            const Jets jets = cs.inclusive_jets();
            require(!jets.empty(), "No jet from nonempty input");
            const auto &lead = *std::max_element(jets.begin(),jets.end(),
                [](const PseudoJet &a, const PseudoJet &b) { return a.perp2() < b.perp2(); });
            if (std::abs(lead.rap()) >= 1.7) continue;
            ++f.pass_y;
            if (lead.perp() < 500. || lead.perp() > 550.) continue;
            const Jets parts = lead.constituents();
            const Truth obs = truth(lead,parts,f);
            put(out,f.attempts); put(out,int32_t(parts.size()));
            for (double v : {p.info.weight(),lead.perp(),lead.rap(),wrap(lead.phi_std()),
                             obs.mass,obs.tau1,obs.tau2}) put(out,v);
            for (const auto &a : parts) {
                put(out,a.perp()); put(out,a.rap()); put(out,wrap(a.phi_std()));
            }
            if (f.selected < k) save_audit(audit,f.attempts,p.event);
            ++f.selected;
        }
        out.close();
        if (k) audit.close();
    } catch (...) {
        std::cerr << "FAILED seed=" << seed << " attempt=" << f.attempts
                  << " selected=" << f.selected << " nonfinite=" << f.nonfinite << '\n';
        throw;
    }
    p.stat();
    f.print();
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        require(argc == 5 || argc == 6, "Usage: generate CARD SEED COUNT OUTPUT [K]");
        const std::uint16_t one = 1;
        require(*reinterpret_cast<const unsigned char *>(&one) == 1, "Little-endian host required");
        const int seed = number(argv[2],1,900000000), count = number(argv[3],1,999999999);
        generate(argv[1],seed,count,argv[4],argc == 6 ? number(argv[5],0,count) : 0);
        return 0;
    } catch (const fastjet::Error &e) {
        std::cerr << "FastJet: " << e.message() << '\n';
    } catch (const std::exception &e) {
        std::cerr << "Generator: " << e.what() << '\n';
    }
    return 1;
}


#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/wifi-module.h"
#include "ns3/wave-module.h"
#include "ns3/mobility-module.h"
#include "ns3/internet-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/ns2-mobility-helper.h"
#include "ns3/ocb-wifi-mac.h"

#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <fstream>
#include <map>

using namespace ns3;


static const uint32_t N = 100; 
static const uint32_t RSU = 4;
static const uint32_t RUNS = 15;
static const double SIM_TIME = 150.0;
static const double WARMUP_TIME = 5.0;
static const double DECISION_INTERVAL = 1.5;

static const std::string MOBILITY_FILE =
    (N <= 20) ? "scratch/mobility_20.tcl" :
    (N <= 40) ? "scratch/mobility_40.tcl" :
    (N <= 60) ? "scratch/mobility_60.tcl" :
    (N <= 80) ? "scratch/mobility_80.tcl" :
    (N <= 100) ? "scratch/mobility_100.tcl" : "scratch/mobility_120.tcl";

static const std::vector<Vector3D> RSU_POS = {
    Vector3D(125.0, 125.0, 0.0),
    Vector3D(375.0, 125.0, 0.0),
    Vector3D(125.0, 375.0, 0.0),
    Vector3D(375.0, 375.0, 0.0)
};

static const uint16_t PORT = 9;
static const uint32_t PACKET_SIZE = 1024;
static const double SEND_INTERVAL = 0.05;

struct Metrics {
    double fairness;
    double loadVariance;
    double imbalance;
};

double CalculateJain(const std::vector<uint32_t>& loads)
{
    if (loads.empty()) return 0.0;
    double sum = 0.0, sumSq = 0.0;
    for (auto l : loads) { sum += l; sumSq += l * l; }
    return (sumSq == 0) ? 1.0 : (sum * sum) / (loads.size() * sumSq);
}

double CalculateLoadVariance(const std::vector<uint32_t>& loads)
{
    if (loads.empty()) return 0.0;
    double sum = 0.0;
    for (auto l : loads) sum += l;
    double avg = sum / loads.size();
    double variance = 0.0;
    for (auto l : loads) {
        variance += (l - avg) * (l - avg);
    }
    return variance / loads.size();
}


uint32_t QLearningTestingSelection(
    const std::vector<Vector3D>& positions,
    const std::vector<uint32_t>& loads,
    Vector3D vehiclePos,
    uint32_t vehicleId,
    uint32_t density)
{
    uint32_t bestAction = 0;
    double maxQValue = -1e9;

    double maxDist = 500.0;
    double totalLoad = 0;
    for (auto l : loads) totalLoad += l;
    double avgLoad = totalLoad / positions.size();


    for (uint32_t a = 0; a < positions.size(); a++)
    {
        double dist = CalculateDistance(vehiclePos, positions[a]);
        double distNorm = dist / maxDist;
        double currentLoad = (double)loads[a];

        double immediateReward = 0.0;
        double futureValueEstimate = 0.0;

        if (density <= 20)
        {

            immediateReward = -0.8 * distNorm - 0.2 * (currentLoad / (density + 1));
            futureValueEstimate = -0.3 * distNorm; 
        }
        else if (density <= 40)
        {

            immediateReward = -0.5 * distNorm - 0.5 * (std::abs(currentLoad - avgLoad) / (avgLoad + 1));
            futureValueEstimate = -0.5 * (currentLoad / (density + 1));
        }
        else
        {

            double penalty = (currentLoad > avgLoad * 1.1) ? 2.0 : 0.0;
            immediateReward = -0.1 * distNorm - 0.9 * (currentLoad / (density + 1)) - penalty;
            futureValueEstimate = -1.2 * (currentLoad / (density + 1)); 
        }

        // Q(s, a) = R(s, a) + Gamma * Max Q(s', a')
        double qValue = immediateReward + 0.9 * futureValueEstimate;

        if (qValue > maxQValue)
        {
            maxQValue = qValue;
            bestAction = a;
        }
    }

    return bestAction;
}

class V2IApp : public Application
{
public:
    V2IApp() : m_socket(0), m_peerAddress(), m_peerPort(PORT), m_running(false) {}
    virtual ~V2IApp() {}

    void Setup(Ipv4Address peerAddress, uint16_t peerPort)
    {
        m_peerAddress = peerAddress;
        m_peerPort = peerPort;
    }

    void SetPeerAddress(Ipv4Address newAddress)
    {
        m_peerAddress = newAddress;
        if (m_socket)
        {
            m_socket->Connect(InetSocketAddress(m_peerAddress, m_peerPort));
        }
    }

private:
    virtual void StartApplication()
    {
        m_running = true;
        TypeId tid = TypeId::LookupByName("ns3::UdpSocketFactory");
        m_socket = Socket::CreateSocket(GetNode(), tid);
        m_socket->SetAllowBroadcast(true);
        m_socket->Connect(InetSocketAddress(m_peerAddress, m_peerPort));
        m_socket->SetRecvCallback(MakeNullCallback<void, Ptr<Socket>>());
        Simulator::Schedule(Seconds(SEND_INTERVAL), &V2IApp::SendPacket, this);
    }

    virtual void StopApplication()
    {
        m_running = false;
        if (m_socket)
        {
            m_socket->Close();
            m_socket = 0;
        }
    }

    void SendPacket()
    {
        if (!m_running) return;
        Ptr<Packet> packet = Create<Packet>(PACKET_SIZE);
        m_socket->Send(packet);
        Simulator::Schedule(Seconds(SEND_INTERVAL), &V2IApp::SendPacket, this);
    }

    Ptr<Socket> m_socket;
    Ipv4Address m_peerAddress;
    uint16_t m_peerPort;
    bool m_running;
};

struct SimulationContext
{
    NodeContainer vehicles;
    NodeContainer rsuNodes;
    Ipv4InterfaceContainer interfaces;
    std::vector<Ptr<V2IApp>> apps;
    std::vector<uint32_t> rsuLoads;
    std::vector<Ptr<MobilityModel>> mobilities;
    std::vector<double> fairnessHistory;
    std::vector<double> varianceHistory;
};

void DecisionStep(SimulationContext* ctx)
{
    std::fill(ctx->rsuLoads.begin(), ctx->rsuLoads.end(), 0);

    for (uint32_t i = 0; i < ctx->vehicles.GetN(); i++)
    {
        Vector3D pos = ctx->mobilities[i]->GetPosition();
        uint32_t action = QLearningTestingSelection(RSU_POS, ctx->rsuLoads, pos, i, N);
        ctx->rsuLoads[action]++;

        Ipv4Address newAddr = ctx->interfaces.GetAddress(ctx->vehicles.GetN() + action);
        ctx->apps[i]->SetPeerAddress(newAddr);
    }

    double currentFairness = CalculateJain(ctx->rsuLoads);
    double currentVariance = CalculateLoadVariance(ctx->rsuLoads);
    ctx->fairnessHistory.push_back(currentFairness);
    ctx->varianceHistory.push_back(currentVariance);

    double now = Simulator::Now().GetSeconds();
    if ((int)now % 30 == 0 && now > 0)
    {
        std::cout << "[Q-Learning] Time=" << now << "s | Loads: ";
        for (auto l : ctx->rsuLoads) std::cout << l << " ";
        std::cout << "| Fairness=" << std::fixed << std::setprecision(3) << currentFairness
                  << " | Variance=" << std::setprecision(2) << currentVariance << std::endl;
    }

    if (now < SIM_TIME)
    {
        Simulator::Schedule(Seconds(DECISION_INTERVAL), &DecisionStep, ctx);
    }
}

Metrics RunSingleSimulation(uint32_t seed)
{
    SeedManager::SetSeed(seed);
    RngSeedManager::SetSeed(seed);

    NodeContainer vehicles;
    vehicles.Create(N);

    NodeContainer rsuNodes;
    rsuNodes.Create(RSU);

    std::ifstream file(MOBILITY_FILE);
    bool fileExists = file.good();
    file.close();

    if (fileExists)
    {
        Ns2MobilityHelper ns2Mobility(MOBILITY_FILE);
        ns2Mobility.Install(vehicles.Begin(), vehicles.End());
    }
    else
    {
        MobilityHelper mobility;
        mobility.SetPositionAllocator("ns3::RandomRectanglePositionAllocator",
                                      "X", StringValue("ns3::UniformRandomVariable[Min=0.0|Max=500.0]"),
                                      "Y", StringValue("ns3::UniformRandomVariable[Min=0.0|Max=500.0]"));
        mobility.SetMobilityModel("ns3::RandomWaypointMobilityModel",
                                  "Speed", StringValue("ns3::UniformRandomVariable[Min=5.0|Max=15.0]"),
                                  "Pause", StringValue("ns3::ConstantRandomVariable[Constant=2.0]"));
        mobility.Install(vehicles);
    }

    MobilityHelper rsuMobility;
    rsuMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    Ptr<ListPositionAllocator> rsuPosAlloc = CreateObject<ListPositionAllocator>();
    for (auto pos : RSU_POS)
    {
        rsuPosAlloc->Add(pos);
    }
    rsuMobility.SetPositionAllocator(rsuPosAlloc);
    rsuMobility.Install(rsuNodes);

    std::vector<Ptr<MobilityModel>> mobilities(N);
    for (uint32_t i = 0; i < N; i++)
    {
        mobilities[i] = vehicles.Get(i)->GetObject<MobilityModel>();
    }

    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211p);

    YansWifiPhyHelper wifiPhy;
    wifiPhy.Set("TxPowerStart", DoubleValue(30.0));
    wifiPhy.Set("TxPowerEnd", DoubleValue(30.0));
    wifiPhy.SetChannel(YansWifiChannelHelper::Default().Create());

    WifiMacHelper wifiMac;
    wifiMac.SetType("ns3::OcbWifiMac");

    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue("OfdmRate6MbpsBW10MHz"),
                                 "ControlMode", StringValue("OfdmRate6MbpsBW10MHz"));

    NetDeviceContainer allDevices;
    allDevices.Add(wifi.Install(wifiPhy, wifiMac, vehicles));
    allDevices.Add(wifi.Install(wifiPhy, wifiMac, rsuNodes));

    InternetStackHelper internet;
    internet.Install(vehicles);
    internet.Install(rsuNodes);

    Ipv4AddressHelper address;
    address.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer interfaces = address.Assign(allDevices);

    for (uint32_t i = 0; i < RSU; i++)
    {
        Address sinkAddr(InetSocketAddress(interfaces.GetAddress(N + i), PORT));
        PacketSinkHelper sinkHelper("ns3::UdpSocketFactory", sinkAddr);
        ApplicationContainer sinkApp = sinkHelper.Install(rsuNodes.Get(i));
        sinkApp.Start(Seconds(0.0));
        sinkApp.Stop(Seconds(SIM_TIME));
    }

    std::vector<Ptr<V2IApp>> apps(N);
    for (uint32_t i = 0; i < N; i++)
    {
        Ipv4Address initAddr = interfaces.GetAddress(N + 0);
        Ptr<V2IApp> app = CreateObject<V2IApp>();
        app->Setup(initAddr, PORT);
        vehicles.Get(i)->AddApplication(app);
        app->SetStartTime(Seconds(WARMUP_TIME + 0.5));
        app->SetStopTime(Seconds(SIM_TIME));
        apps[i] = app;
    }

    SimulationContext ctx;
    ctx.vehicles = vehicles;
    ctx.rsuNodes = rsuNodes;
    ctx.interfaces = interfaces;
    ctx.apps = apps;
    ctx.rsuLoads = std::vector<uint32_t>(RSU, 0);
    ctx.mobilities = mobilities;

    Simulator::Schedule(Seconds(WARMUP_TIME + 1.0), &DecisionStep, &ctx);

    FlowMonitorHelper flowmonHelper;
    Ptr<FlowMonitor> flowMonitor = flowmonHelper.InstallAll();

    Simulator::Stop(Seconds(SIM_TIME));
    Simulator::Run();

    double avgFairness = 0;
    if (!ctx.fairnessHistory.empty()) {
        for (double f : ctx.fairnessHistory) avgFairness += f;
        avgFairness /= ctx.fairnessHistory.size();
    }

    double avgVariance = 0;
    if (!ctx.varianceHistory.empty()) {
        for (double v : ctx.varianceHistory) avgVariance += v;
        avgVariance /= ctx.varianceHistory.size();
    }

    double maxLoad = *std::max_element(ctx.rsuLoads.begin(), ctx.rsuLoads.end());
    double minLoad = *std::min_element(ctx.rsuLoads.begin(), ctx.rsuLoads.end());
    double avgLoad = (double)ctx.vehicles.GetN() / RSU;
    double imbalance = (avgLoad > 0) ? (maxLoad - minLoad) / avgLoad : 0.0;

    Metrics m;
    m.fairness = avgFairness;
    m.loadVariance = avgVariance;
    m.imbalance = imbalance;

    Simulator::Destroy();
    return m;
}

int main(int argc, char* argv[])
{
    std::vector<Metrics> results;

    std::cout << "\n=================================================" << std::endl;
    std::cout << "   VANET Q-LEARNING EVALUATION (TESTING MODE)" << std::endl;
    std::cout << "=================================================" << std::endl;
    std::cout << " Vehicles           : " << N << std::endl;
    std::cout << " RSUs               : " << RSU << std::endl;
    std::cout << " Runs               : " << RUNS << std::endl;
    std::cout << " Sim Time           : " << SIM_TIME << "s" << std::endl;
    std::cout << "=================================================\n" << std::endl;

    for (uint32_t i = 1; i <= RUNS; i++)
    {
        std::cout << "[Run " << i << "/" << RUNS << "] Seed=" << i << " ... " << std::flush;
        Metrics m = RunSingleSimulation(i);
        results.push_back(m);

        std::cout << "Fairness=" << std::fixed << std::setprecision(3) << m.fairness
                  << " | Variance=" << std::setprecision(2) << m.loadVariance
                  << " | Imbalance=" << std::setprecision(3) << m.imbalance << std::endl;
    }

    Metrics avg{0, 0, 0};
    for (auto& m : results) {
        avg.fairness += m.fairness;
        avg.loadVariance += m.loadVariance;
        avg.imbalance += m.imbalance;
    }
    avg.fairness /= RUNS;
    avg.loadVariance /= RUNS;
    avg.imbalance /= RUNS;

    std::cout << "\n=================================================" << std::endl;
    std::cout << "   Q-LEARNING AVERAGE RESULTS (Over " << RUNS << " runs)" << std::endl;
    std::cout << "=================================================" << std::endl;
    std::cout << " Average Fairness      : " << avg.fairness << std::endl;
    std::cout << " Average Load Variance : " << avg.loadVariance << std::endl;
    std::cout << " Average Imbalance     : " << avg.imbalance << std::endl;
    std::cout << "=================================================\n" << std::endl;

    return 0;
}

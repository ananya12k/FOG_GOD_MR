#include <System.h>
#include <MapPoint.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sophus/se3.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std;

namespace {
struct Sample { double timestamp; string path; };
struct Options {
    string vocabulary, settings, manifest, output, mapPoints;
    size_t start = 0, end = numeric_limits<size_t>::max(), maxFrames = numeric_limits<size_t>::max();
    bool paced = false;
};

string stateName(int state) {
    switch(state) {
        case -1: return "SYSTEM_NOT_READY";
        case 0: return "NO_IMAGES_YET";
        case 1: return "NOT_INITIALIZED";
        case 2: return "OK";
        case 3: return "RECENTLY_LOST";
        case 4: return "LOST";
        case 5: return "OK_KLT";
        default: return "UNKNOWN";
    }
}

Options parseArgs(int argc, char** argv) {
    Options options;
    for(int i=1; i<argc; ++i) {
        const string arg(argv[i]);
        const auto value = [&](const string& name) -> string {
            if(i+1 >= argc) throw runtime_error("missing value for " + name);
            return argv[++i];
        };
        if(arg=="--vocabulary") options.vocabulary=value(arg);
        else if(arg=="--settings") options.settings=value(arg);
        else if(arg=="--manifest") options.manifest=value(arg);
        else if(arg=="--output") options.output=value(arg);
        else if(arg=="--map-points") options.mapPoints=value(arg);
        else if(arg=="--start-frame") options.start=stoull(value(arg));
        else if(arg=="--end-frame") options.end=stoull(value(arg));
        else if(arg=="--max-frames") options.maxFrames=stoull(value(arg));
        else if(arg=="--playback") { const string mode=value(arg); options.paced=(mode=="paced"); if(mode!="paced" && mode!="offline") throw runtime_error("playback must be offline or paced"); }
        else throw runtime_error("unknown argument: " + arg);
    }
    if(options.vocabulary.empty() || options.settings.empty() || options.manifest.empty() || options.output.empty())
        throw runtime_error("required: --vocabulary --settings --manifest --output");
    return options;
}

vector<Sample> loadManifest(const string& path) {
    ifstream input(path);
    if(!input) throw runtime_error("cannot open manifest: " + path);
    vector<Sample> samples;
    string line;
    while(getline(input,line)) {
        if(line.empty() || line[0]=='#') continue;
        const size_t comma=line.find(',');
        if(comma==string::npos) throw runtime_error("malformed manifest line: " + line);
        Sample sample{stod(line.substr(0,comma)), line.substr(comma+1)};
        if(!samples.empty() && sample.timestamp <= samples.back().timestamp) throw runtime_error("timestamps are not strictly increasing");
        samples.push_back(sample);
    }
    if(samples.empty()) throw runtime_error("manifest is empty");
    return samples;
}

struct MeiRectifier {
    bool enabled=false;
    cv::Mat mapX, mapY;
    int sourceWidth=0, sourceHeight=0, outputWidth=0, outputHeight=0;
    void configure(const string& settings) {
        cv::FileStorage fs(settings, cv::FileStorage::READ);
        int flag=0; fs["Benchmark.RectifyMEI"] >> flag; enabled=flag!=0;
        if(!enabled) return;
        double xi,k1,k2,p1,p2,gamma1,gamma2,u0,v0,fx,fy,cx,cy;
        fs["Benchmark.SourceWidth"]>>sourceWidth; fs["Benchmark.SourceHeight"]>>sourceHeight;
        fs["Camera.width"]>>outputWidth; fs["Camera.height"]>>outputHeight;
        fs["Benchmark.MEI.xi"]>>xi; fs["Benchmark.MEI.k1"]>>k1; fs["Benchmark.MEI.k2"]>>k2;
        fs["Benchmark.MEI.p1"]>>p1; fs["Benchmark.MEI.p2"]>>p2;
        fs["Benchmark.MEI.gamma1"]>>gamma1; fs["Benchmark.MEI.gamma2"]>>gamma2;
        fs["Benchmark.MEI.u0"]>>u0; fs["Benchmark.MEI.v0"]>>v0;
        fs["Camera1.fx"]>>fx; fs["Camera1.fy"]>>fy; fs["Camera1.cx"]>>cx; fs["Camera1.cy"]>>cy;
        if(sourceWidth<=0 || sourceHeight<=0 || outputWidth<=0 || outputHeight<=0 || xi<=0 || fx<=0 || fy<=0)
            throw runtime_error("invalid MEI rectification settings");
        mapX.create(outputHeight,outputWidth,CV_32F); mapY.create(outputHeight,outputWidth,CV_32F);
        for(int v=0; v<outputHeight; ++v) for(int u=0; u<outputWidth; ++u) {
            const double X=(u-cx)/fx, Y=(v-cy)/fy, Z=1.0;
            const double norm=sqrt(X*X+Y*Y+Z*Z), denom=Z+xi*norm;
            const double x=X/denom, y=Y/denom, r2=x*x+y*y;
            const double radial=1.0+k1*r2+k2*r2*r2;
            const double xd=x*radial+2.0*p1*x*y+p2*(r2+2.0*x*x);
            const double yd=y*radial+p1*(r2+2.0*y*y)+2.0*p2*x*y;
            mapX.at<float>(v,u)=static_cast<float>(gamma1*xd+u0);
            mapY.at<float>(v,u)=static_cast<float>(gamma2*yd+v0);
        }
    }
    cv::Mat apply(const cv::Mat& image) const {
        if(!enabled) return image;
        if(image.cols!=sourceWidth || image.rows!=sourceHeight) throw runtime_error("image dimensions do not match MEI calibration");
        cv::Mat rectified; cv::remap(image,rectified,mapX,mapY,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
        return rectified;
    }
};

double coverage(const vector<cv::KeyPoint>& keys, int width, int height) {
    bool occupied[6][8]={{false}}; int count=0;
    for(const auto& key:keys) {
        const int x=min(7,max(0,static_cast<int>(key.pt.x*8.0/width)));
        const int y=min(5,max(0,static_cast<int>(key.pt.y*6.0/height)));
        if(!occupied[y][x]) { occupied[y][x]=true; ++count; }
    }
    return count/48.0;
}

bool finitePose(const Sophus::SE3f& pose) {
    const Eigen::Matrix4f matrix=pose.matrix();
    return matrix.array().isFinite().all();
}

void writePose(ofstream& output, double timestamp, const Sophus::SE3f& Tcw) {
    const Sophus::SE3f Twc=Tcw.inverse();
    const Eigen::Vector3f t=Twc.translation(); const Eigen::Quaternionf q=Twc.unit_quaternion();
    output<<fixed<<setprecision(9)<<timestamp<<" "<<t.x()<<" "<<t.y()<<" "<<t.z()<<" "<<q.x()<<" "<<q.y()<<" "<<q.z()<<" "<<q.w()<<"\n";
}
}

int main(int argc, char** argv) try {
    const Options options=parseArgs(argc,argv);
    const vector<Sample> samples=loadManifest(options.manifest);
    MeiRectifier rectifier; rectifier.configure(options.settings);
    cv::FileStorage settings(options.settings,cv::FileStorage::READ);
    int width=0,height=0; settings["Camera.width"]>>width; settings["Camera.height"]>>height;

    ofstream frames(options.output+"/frame_stats.csv"), features(options.output+"/feature_stats.csv");
    ofstream mapping(options.output+"/mapping_stats.csv"), events(options.output+"/events.csv");
    ofstream online(options.output+"/trajectory_online.txt");
    if(!frames || !features || !mapping || !events || !online) throw runtime_error("cannot create output files");
    frames<<"frame_index,timestamp_s,tracking_state,tracking_state_name,pose_valid,tracking_succeeded,processing_ms,tracked_map_points\n";
    features<<"frame_index,timestamp_s,detected_orb_keypoints,tracked_keypoints,grid_coverage_8x6,pose_optimizer_candidates,pose_optimizer_accepted,pose_optimizer_rejected,pose_optimizer_inlier_ratio,descriptor_distance_mean,descriptor_distance_median,map_point_frame_lifetime_mean,map_point_frame_lifetime_median,map_point_observations_mean,map_point_observations_median,reprojection_mean_px,reprojection_median_px,reprojection_rmse_px\n";
    mapping<<"frame_index,timestamp_s,active_keyframes,valid_map_points,atlas_maps,map_change_index,map_points_created,map_points_culled,local_ba_count,local_ba_runtime_ms,loop_closure_count\n";
    events<<"frame_index,timestamp_s,event,detail\n";
    frames<<fixed<<setprecision(9); features<<fixed<<setprecision(9); mapping<<fixed<<setprecision(9); events<<fixed<<setprecision(9);

    ORB_SLAM3::System slam(options.vocabulary,options.settings,ORB_SLAM3::System::MONOCULAR,false);
    const size_t stop=min(samples.size(),options.end==numeric_limits<size_t>::max()?samples.size():options.end+1);
    size_t processed=0; int previousState=-999, previousMaps=0, previousKeyframes=0, previousMapChange=0;
    auto wallStart=chrono::steady_clock::now(); const double dataStart=samples[min(options.start,samples.size()-1)].timestamp;
    for(size_t index=options.start; index<stop && processed<options.maxFrames; ++index,++processed) {
        if(options.paced) {
            const double target=samples[index].timestamp-dataStart;
            const double elapsed=chrono::duration<double>(chrono::steady_clock::now()-wallStart).count();
            if(target>elapsed) this_thread::sleep_for(chrono::duration<double>(target-elapsed));
        }
        cv::Mat raw=cv::imread(samples[index].path,cv::IMREAD_UNCHANGED);
        if(raw.empty()) throw runtime_error("unreadable image: "+samples[index].path);
        cv::Mat image=rectifier.apply(raw);
        const auto begin=chrono::steady_clock::now();
        const Sophus::SE3f Tcw=slam.TrackMonocular(image,samples[index].timestamp,{},samples[index].path);
        const double milliseconds=chrono::duration<double,milli>(chrono::steady_clock::now()-begin).count();
        const int state=slam.GetTrackingState();
        const bool succeeded=state==2 || state==5;
        const bool valid=succeeded && finitePose(Tcw);
        const auto stats=slam.GetBenchmarkFrameStats(); const auto keys=slam.GetTrackedKeyPointsUn();
        if(valid) writePose(online,samples[index].timestamp,Tcw);
        frames<<index<<","<<setprecision(12)<<samples[index].timestamp<<","<<state<<","<<stateName(state)<<","<<valid<<","<<succeeded<<","<<milliseconds<<","<<stats.trackedMapPoints<<"\n";
        const double ratio=stats.poseCandidates>0?static_cast<double>(stats.poseAccepted)/stats.poseCandidates:numeric_limits<double>::quiet_NaN();
        features<<index<<","<<samples[index].timestamp<<","<<stats.detectedKeypoints<<","<<stats.trackedMapPoints<<","<<coverage(keys,width,height)<<","<<stats.poseCandidates<<","<<stats.poseAccepted<<","<<stats.poseRejected<<","<<ratio<<",,,"<<stats.mapPointFrameLifetimeMean<<","<<stats.mapPointFrameLifetimeMedian<<","<<stats.mapPointObservationsMean<<","<<stats.mapPointObservationsMedian<<","<<stats.reprojectionMean<<","<<stats.reprojectionMedian<<","<<stats.reprojectionRMSE<<"\n";
        mapping<<index<<","<<samples[index].timestamp<<","<<stats.activeKeyframes<<","<<stats.validMapPoints<<","<<stats.atlasMaps<<","<<stats.mapChangeIndex<<",,,,,\n";
        if(state!=previousState) events<<index<<","<<samples[index].timestamp<<",tracking_state,"<<stateName(previousState)<<"->"<<stateName(state)<<"\n";
        if(stats.atlasMaps>previousMaps) events<<index<<","<<samples[index].timestamp<<",atlas_map_created,count="<<stats.atlasMaps<<"\n";
        if(static_cast<int>(stats.activeKeyframes)>previousKeyframes) events<<index<<","<<samples[index].timestamp<<",keyframe_inserted,count="<<stats.activeKeyframes<<"\n";
        if(stats.mapChangeIndex>previousMapChange) events<<index<<","<<samples[index].timestamp<<",map_big_change,index="<<stats.mapChangeIndex<<" (loop_or_global_optimization)\n";
        previousState=state; previousMaps=stats.atlasMaps; previousKeyframes=stats.activeKeyframes; previousMapChange=stats.mapChangeIndex;
    }
    slam.Shutdown();
    slam.SaveTrajectoryTUMMonocular(options.output+"/trajectory_final.txt");
    slam.SaveKeyFrameTrajectoryTUM(options.output+"/keyframe_trajectory.txt");
    if(!options.mapPoints.empty()) {
        ofstream points(options.mapPoints);
        if(!points) throw runtime_error("cannot create map point export: "+options.mapPoints);
        points<<fixed<<setprecision(7);
        for(auto* point:slam.GetAllMapPoints()) if(point && !point->isBad()) {
            const Eigen::Vector3f xyz=point->GetWorldPos();
            if(xyz.array().isFinite().all()) points<<xyz.x()<<" "<<xyz.y()<<" "<<xyz.z()<<"\n";
        }
    }
    return 0;
} catch(const exception& error) {
    cerr<<"benchmark error: "<<error.what()<<endl; return 2;
}

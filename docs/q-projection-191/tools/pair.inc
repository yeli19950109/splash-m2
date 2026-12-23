
      if (const char *schedule = std::getenv("Q_SCHEDULE")) {
        std::map<uint32_t,std::vector<float>> reference;
        std::map<uint32_t,std::vector<uint32_t>> tokensRef;
        std::istringstream todo(schedule);
        std::string pair;
        unsigned id = 0;
        while (todo >> pair) {
          const char mode = pair[0];
          const uint32_t count = static_cast<uint32_t>(std::stoul(pair.substr(1)));
          if (count > promptTokens || (mode!='A' && mode!='B' && mode!='a' && mode!='b'))
            throw std::runtime_error("invalid Q trial");
          const bool warm = mode=='a' || mode=='b';
          qTrial = mode=='B'||mode=='b';
          qFused = qPlain = 0;
          const auto ids = chatPrompt(kQwenChat,count);
          lanes[0].finished = false;
          const auto before=executor.telemetry();
          uint64_t evals=0;
          double aneTime=0;
#ifdef WITH_MIXER
          const auto aneBefore=mixer.served();
#endif
          const int thermalStart = (int)NSProcessInfo.processInfo.thermalState;
          const auto start=std::chrono::steady_clock::now();
          prefill(executor,lanes[0],ids,answer);
          const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
          const auto after=executor.telemetry();
          const double gpu=(after.totalPrefillGpuSeconds-before.totalPrefillGpuSeconds)*1000.0;
          const auto logits=model::RuntimeInstrumentation::lastLogits(executor,0).first(descriptor.capabilities.vocabularySize);
          auto &ref=reference[count];
          if (ref.empty()) ref.assign(logits.begin(), logits.end());
          uint64_t bits=0xcbf29ce484222325ULL;
          for (const float v : logits) {
            if (!std::isfinite(v)) throw std::runtime_error("invalid logit");
            bits=(bits^std::bit_cast<uint32_t>(v))*0x100000001b3ULL;
          }
          if (std::memcmp(ref.data(),logits.data(),logits.size_bytes()))
            throw std::runtime_error("prefill logits differ at "+pair);
          const auto anchor=model::RuntimeInstrumentation::pendingToken(executor,lanes[0].id).value();
          const auto baseline=qPlain, fused=qFused;
          unsigned expected=(count/2048+(count%2048>=256))*10;
#ifdef WITH_MIXER
          evals=mixer.served().evaluations-aneBefore.evaluations;
          aneTime=mixer.served().milliseconds-aneBefore.milliseconds;
          if (mixer.retired() || after.aneFfnReruns!=before.aneFfnReruns || evals!=4*expected)
            throw std::runtime_error("ANE mismatch "+std::to_string(evals)+" "+mixer.reason());
#else
          if (count%2048>128 && count%2048<256) expected+=10;
#endif
          if ((qTrial ? baseline : fused) || (qTrial ? fused : baseline)!=expected)
            throw std::runtime_error("wrong Q path "+pair+" "+std::to_string(baseline)+"/"+std::to_string(fused));
          std::vector<uint32_t> answerIds{anchor};
          outputDigest=0xcbf29ce484222325ULL;
          retained=&answerIds;
          double decodeMs=0;
          for (unsigned c=0;c<cycles && !lanes[0].finished;++c)
            decodeMs+=1000*decodeCycle(backend,executor,std::span<Lane>(&lanes[0],1)).wallSeconds;
          retained=nullptr;
          if (qPlain!=baseline || qFused!=fused) throw std::runtime_error("affected decode");
          auto &expectedIds=tokensRef[count];
          if (expectedIds.empty()) expectedIds=answerIds;
          if (expectedIds!=answerIds) throw std::runtime_error("decode tokens differ "+pair);
          std::printf("RUN,%u,%u,%c,%u,%.5f,%.5f,%u,%u,%llu,%.5f,%016llx,%u,%zu,%016llx,%.5f,%d,%d\n",
                      ++id,warm?1:0,qTrial?'B':'A',count,ms,gpu,baseline,fused,
                      (unsigned long long)evals,aneTime,(unsigned long long)bits,
                      anchor,answerIds.size(),(unsigned long long)outputDigest,decodeMs,thermalStart,
                      (int)NSProcessInfo.processInfo.thermalState);
          std::fflush(stdout);
          executor.end(lanes[0].id);
        }
        return 0;
      }

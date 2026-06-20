#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree05 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[14] <= -0.6388041079044342) {
                                return -1.3711222815053743f;
                            }

                            else {
                                if (x[14] <= -0.39103445410728455) {
                                    return -1.3711222815053747f;
                                }

                                else {
                                    return -1.3711222815053745f;
                                }
                            }
                        }

                        else {
                            if (x[11] <= 0.8746006786823273) {
                                if (x[11] <= 0.43947499990463257) {
                                    return 1.5673607638671339f;
                                }

                                else {
                                    return 0.7419817353013032f;
                                }
                            }

                            else {
                                if (x[11] <= 1.428735077381134) {
                                    return -0.56636407339553f;
                                }

                                else {
                                    return -1.36316990761392f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }
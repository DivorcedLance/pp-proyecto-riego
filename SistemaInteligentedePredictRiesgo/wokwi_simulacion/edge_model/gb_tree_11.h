#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree11 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            return -1.1998694104682495f;
                        }

                        else {
                            if (x[11] <= 0.8746006786823273) {
                                if (x[12] <= -0.689834713935852) {
                                    return 0.7247409489999272f;
                                }

                                else {
                                    return 1.2840664031178408f;
                                }
                            }

                            else {
                                if (x[13] <= -0.20215241611003876) {
                                    return -0.5920313440435633f;
                                }

                                else {
                                    return -1.1998694104682492f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }
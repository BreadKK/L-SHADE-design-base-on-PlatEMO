classdef L_SHADE < ALGORITHM
% <2014> <single> <real> <large/none> <constrained/none>
% L-SHADE: Success-history based adaptive DE with linear population size reduction
%------------------------------- Reference --------------------------------
% R. Tanabe and A. Fukunaga. Improving the search performance of SHADE
% using linear population size reduction. Proceedings of the IEEE Congress
% on Evolutionary Computation, 2014.
%------------------------------- Copyright --------------------------------
% Copyright (c) 2025 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    properties(SetAccess = private)
        memorySizeH   = 20;          % memorySizeH   --- 20  --- Size of historical memories for F and CR
        pBestRate     = 0.11;        % pBestRate     --- 0.11 --- Rate of p-best individuals in the current population
        initPopFactor = 18;          % initPopFactor --- 18  --- Initial population size factor (N_init = initPopFactor*D)
        minPopSize    = 4;           % minPopSize    --- 4   --- Minimum population size
        arcRate       = 2.0;         % arcRate       --- 2   --- Archive size factor (|A|max = arcRate*N)
    end
    
    methods
        %% Default parameters of the algorithm
        function Setting(Algorithm)
            [Algorithm.memorySizeH,Algorithm.pBestRate,Algorithm.initPopFactor,...
             Algorithm.minPopSize,Algorithm.arcRate] = ...
                Algorithm.ParameterSet(20,0.11,18,4,2.0);
        end
        function main(Algorithm,Problem)
            %% Parameter setting
            Algorithm.Setting();
            
            %% Initialization
            D          = Problem.D;
            NPinit     = max(1,round(Algorithm.initPopFactor*D));
            Problem.N  = NPinit;
            Population = Problem.Initialization(NPinit);
            Archive    = [];
            MCR        = 0.5.*ones(Algorithm.memorySizeH,1);
            MF         = 0.5.*ones(Algorithm.memorySizeH,1);
            k          = 1;
            MAX_NFE    = Problem.maxFE;
            
            %% Optimization
            while Algorithm.NotTerminated(Population)
                NP       = length(Population);
                PopDec   = Population.decs;
                AllPop   = [Population,Archive];
                AllDec   = AllPop.decs;
                memIndex = randi(Algorithm.memorySizeH,NP,1);
                % Sample control parameters
                muF  = MF(memIndex);
                muCR = MCR(memIndex);
                F    = muF + 0.1.*tan(pi.*(rand(NP,1)-0.5));
                while any(F<=0)
                    bad    = F<=0;
                    F(bad) = muF(bad) + 0.1.*tan(pi.*(rand(sum(bad),1)-0.5));
                end
                F  = min(F,1);
                CR = muCR + 0.1.*randn(NP,1);
                CR = max(0,min(1,CR));
                % p-best selection
                fitness    = FitnessSingle(Population);
                [~,rank]   = sort(fitness);
                pNum       = max(round(Algorithm.pBestRate*NP),2);
                pBestIndex = rank(ceil(rand(NP,1).*pNum));
                % Mutation and crossover
                OffDec = PopDec;
                for i = 1 : NP
                    r1 = randi(NP);
                    while r1 == i || r1 == pBestIndex(i)
                        r1 = randi(NP);
                    end
                    r2 = randi(length(AllPop));
                    while r2 == i || r2 == r1 || r2 == pBestIndex(i)
                        r2 = randi(length(AllPop));
                    end
                    Vi    = PopDec(i,:) + F(i).*(PopDec(pBestIndex(i),:)-PopDec(i,:)) + F(i).*(PopDec(r1,:)-AllDec(r2,:));
                    jrand = randi(Problem.D);
                    mask  = rand(1,Problem.D) < CR(i);
                    mask(jrand) = true;
                    trial       = PopDec(i,:);
                    trial(mask) = Vi(mask);
                    OffDec(i,:) = trial;
                end
                % Bound handling
                lower   = repmat(Problem.lower,NP,1);
                upper   = repmat(Problem.upper,NP,1);
                lowPos  = OffDec < lower;
                highPos = OffDec > upper;
                OffDec(lowPos)  = (PopDec(lowPos) + lower(lowPos))./2;
                OffDec(highPos) = (PopDec(highPos) + upper(highPos))./2;
                Offspring = Problem.Evaluation(OffDec);
                % Selection and archive update
                offFit  = FitnessSingle(Offspring);
                delta   = fitness - offFit;
                success = delta > 0;
                Archive = [Archive,Population(success)];
                if ~isempty(Archive)
                    maxA = round(Algorithm.arcRate*NP);
                    if length(Archive) > maxA
                        Archive = Archive(randperm(length(Archive),maxA));
                    end
                end
                Population(success) = Offspring(success);
                % Update historical memories
                if any(success)
                    w      = delta(success)./sum(delta(success));
                    SF     = F(success);
                    SCR    = CR(success);
                    MF(k)  = (w'*(SF.^2))./(w'*SF);
                    MCR(k) = w'*SCR;
                    k      = k + 1;
                    if k > Algorithm.memorySizeH
                        k = 1;
                    end
                end
                % Linear population size reduction
                NPnext = round((Algorithm.minPopSize-NPinit)/MAX_NFE*Problem.FE + NPinit);
                NPnext = max(Algorithm.minPopSize,NPnext);
                if NPnext < length(Population)
                    [~,rank]   = sort(FitnessSingle(Population));
                    Population = Population(rank(1:NPnext));
                    if ~isempty(Archive)
                        maxA = round(Algorithm.arcRate*NPnext);
                        if length(Archive) > maxA
                            Archive = Archive(randperm(length(Archive),maxA));
                        end
                    end
                    Problem.N = NPnext;
                end
            end
        end
    end
end
